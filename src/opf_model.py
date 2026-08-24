from __future__ import annotations

from datetime import datetime
from functools import partial
from math import cos, pi, sin
from typing import Literal, cast

import numpy as np
import pyomo.environ as pyo  # type: ignore
import typsa
from pyomo.core.expr import NumericExpression  # type: ignore
from pyomo.core.expr.relational_expr import (  # type: ignore
    EqualityExpression,
    InequalityExpression,
)
from typsa.components import CommittableGenerator, CustomLineParameters, SimpleGenerator
from typsa.components.line import Line
from typsa.components.transformer import (
    CustomTransformerParameters,
    Transformer,
)
from typsa.time_variation import Series, SnapshotsType, TimestampSnapshots

type Branch[T: SnapshotsType] = Line[T] | Transformer[T]


def arg(x: np.ndarray) -> np.ndarray:
    return np.atan2(np.imag(x), np.real(x))


class OptimalPowerFlowModel(pyo.ConcreteModel):
    def __init__(
        self,
        network: typsa.Network[TimestampSnapshots],
        v_mag_pu_min: float,
        v_mag_pu_max: float,
    ) -> None:
        super().__init__()  # type: ignore

        # Calculate branch x,r,g,b values:
        network._pypsa_network.calculate_dependent_values()

        self.network = network
        self.v_mag_pu_min = v_mag_pu_min
        self.v_mag_pu_max = v_mag_pu_max
        self.branches = {
            l: br
            for l, br in enumerate(
                list(network.lines.all.values())
                + list(network.transformers.all.values())
            )
        }
        self.buses = {i: bus for i, bus in enumerate(network.buses.all.values())}
        self.bus_names = [bus.name for bus in self.buses.values()]
        self.generators = {
            g.name: g
            for g in network.generators.all.values()
            if isinstance(g, (SimpleGenerator, CommittableGenerator))
        }

        self._add_sets()
        self._add_parameters()
        self._add_variables()
        self._add_objective()
        self._add_constraints()

    def _add_sets(self) -> None:
        non_load_buses = [self.bus_names.index(g.bus) for g in self.generators.values()]
        slack_bus = non_load_buses.pop()
        self.slack_bus_index = pyo.Set(initialize=[slack_bus])
        self.generator_bus_index = pyo.Set(
            initialize=[bus for bus in non_load_buses if bus != slack_bus]
        )
        self.load_bus_index = pyo.Set(
            initialize=[bus for bus in self.buses if bus not in non_load_buses]
        )
        self.bus_index = pyo.Set(initialize=self.buses.keys())

        self.branch_index = pyo.Set(initialize=self.branches.keys())

        self.generator_index = pyo.Set(initialize=self.generators.keys())

        self.time_index = pyo.Set(initialize=self.network.snapshots.timestamps)

    def _add_parameters(self) -> None:
        zeros = np.zeros((len(self.branches), len(self.buses)), dtype=complex)
        self.y_f = zeros  # Branch-from-bus admittance matrix.
        self.y_t = zeros  # Branch-to-bus admittance matrix.
        c_f = zeros  # Branch-from-bus incidence matrix.
        c_t = zeros  # Branch-to-bus incidence matrix.
        for l, branch in self.branches.items():
            bus_i = self.bus_names.index(branch.bus0)
            bus_k = self.bus_names.index(branch.bus1)
            params = cast(
                CustomLineParameters | CustomTransformerParameters, branch.parameters
            )  # From `calculate_dependent_values`.
            z = params.r + 1j * params.x
            y = 1 / z
            y_sh = params.g + 1j * params.b
            a = (
                params.tap_ratio
                * (cos(params.phase_shift) + 1j * sin(params.phase_shift))
                if isinstance(params, CustomTransformerParameters)
                else 1
            )
            self.y_f[l, bus_i] = (y_sh / 2 + y) / (abs(a) ** 2)
            self.y_f[l, bus_k] = -y / (a.conjugate())
            self.y_t[l, bus_i] = -y / a
            self.y_t[l, bus_k] = y_sh / 2 + y
            c_f[l, bus_i] = 1
            c_t[l, bus_k] = 1
        y = (
            c_f.transpose() @ self.y_f + c_t.transpose() @ self.y_t
        )  # Bus admittance matrix.
        self.g = np.real(y)
        self.b = np.imag(y)

        loads_by_bus = self.network.loads.grouped_by_bus.items()
        self.load_real_powers: dict[tuple[int, datetime], float] = {
            (bus_i, t): sum(
                load.p_set.input[t] if isinstance(load.p_set, Series) else load.p_set
                for load in loads.values()
            )
            for bus, loads in loads_by_bus
            for t in self.network.snapshots.timestamps
            if (bus_i := self.bus_names.index(bus)) in self.load_bus_index
        }
        self.load_reactive_powers: dict[tuple[int, datetime], float] = {
            (bus_i, t): sum(
                load.q_set.input[t] if isinstance(load.q_set, Series) else load.q_set
                for load in loads.values()
            )
            for bus, loads in loads_by_bus
            for t in self.network.snapshots.timestamps
            if (bus_i := self.bus_names.index(bus)) in self.load_bus_index
        }

    def _add_variables(self) -> None:
        self.generator_real_powers = pyo.Var(
            self.generator_index,
            self.time_index,
            within=pyo.NonNegativeReals,  # type: ignore
            bounds=self._real_power_bounds,
        )
        self.reactive_powers = pyo.Var(
            self.bus_index,
            self.time_index,
            within=pyo.Reals,  # type: ignore
        )
        self.voltage_magnitudes = pyo.Var(
            self.bus_index,
            self.time_index,
            bounds=self._voltage_magnitude_bounds,
        )
        self.voltage_angles = pyo.Var(
            self.bus_index,
            self.time_index,
            within=pyo.Reals,  # type: ignore
            bounds=(-pi, pi),
        )

    @staticmethod
    def _real_power_bounds(
        model: OptimalPowerFlowModel, generator_name: str, t: datetime
    ) -> tuple[float, float]:
        generator = model.generators[generator_name]
        return (
            0,
            generator.p_max_pu.input[t]
            if isinstance(generator.p_max_pu, Series)
            else generator.p_max_pu,
        )

    @staticmethod
    def _voltage_magnitude_bounds(
        model: OptimalPowerFlowModel, bus_i: str, t: datetime
    ) -> tuple[float, float]:
        return (model.v_mag_pu_min, model.v_mag_pu_max)

    def _add_objective(self) -> None:
        # Minimize system cost:
        self.cost = pyo.Objective(
            expr=sum(
                (
                    g.marginal_cost.input[t]
                    if isinstance(g.marginal_cost, Series)
                    else g.marginal_cost
                )
                * self.generator_real_powers[g.name, t]  # type: ignore
                + (
                    g.marginal_cost_quadratic.input[t]
                    if isinstance(g.marginal_cost_quadratic, Series)
                    else g.marginal_cost_quadratic
                )
                * self.generator_real_powers[g.name, t] ** 2  # type: ignore
                for g in self.generators.values()
                for t in self.network.snapshots.timestamps
            )
        )

    def _add_constraints(self) -> None:
        self._add_power_flow_constraints()
        self._add_branch_loading_constraint()
        self._add_bus_type_constraints()

    def _add_power_flow_constraints(self) -> None:
        self.real_power_flow_constraint = pyo.Constraint(
            self.bus_index, self.time_index, rule=self._real_power_flow_rule
        )
        self.reactive_power_flow_constraint = pyo.Constraint(
            self.bus_index, self.time_index, rule=self._reactive_power_flow_rule
        )

    @staticmethod
    def _real_power_flow_rule(
        model: OptimalPowerFlowModel, bus_i: int, t: datetime
    ) -> EqualityExpression:
        injections = [
            model.generator_real_powers[g.name, t]
            for g in model.generators.values()
            if g.bus == model.bus_names[bus_i]
        ]
        if bus_i in model.load_bus_index:
            injections.append(model.load_real_powers[bus_i, t])  # type: ignore
        withdrawals = [  # type: ignore
            model.voltage_magnitudes[bus_i, t]
            * model.voltage_magnitudes[bus_k, t]  # type: ignore
            * (
                model.g[(bus_i, bus_k)]
                * pyo.cos(  # type: ignore
                    model.voltage_angles[bus_i, t] - model.voltage_angles[bus_k, t]  # type: ignore
                )
                + model.b[(bus_i, bus_k)]
                * pyo.sin(  # type: ignore
                    model.voltage_angles[bus_i, t] - model.voltage_angles[bus_k, t]  # type: ignore
                )
            )
            for bus_k in model.buses
        ]
        return sum(injections) == sum(withdrawals)  # type: ignore

    @staticmethod
    def _reactive_power_flow_rule(
        model: OptimalPowerFlowModel, bus_i: int, t: datetime
    ) -> EqualityExpression:
        injection = model.reactive_powers[bus_i, t]
        withdrawals = [  # type: ignore
            model.voltage_magnitudes[bus_i, t]
            * model.voltage_magnitudes[bus_k, t]  # type: ignore
            * (
                model.g[bus_i, bus_k]
                * pyo.sin(  # type: ignore
                    model.voltage_angles[bus_i, t] - model.voltage_angles[bus_k, t]  # type: ignore
                )
                - model.b[bus_i, bus_k]
                * pyo.cos(  # type: ignore
                    model.voltage_angles[bus_i, t] - model.voltage_angles[bus_k, t]  # type: ignore
                )
            )
            for bus_k in model.buses
        ]
        return injection == sum(withdrawals)  # type: ignore

    def _add_branch_loading_constraint(self) -> None:
        self.branch_loading_constraint = pyo.Constraint(
            self.branch_index,
            self.time_index,
            rule=partial(self._branch_loading_rule, from_or_to="from"),
        )
        self.reverse_branch_loading_constraint = pyo.Constraint(
            self.branch_index,
            self.time_index,
            rule=partial(self._branch_loading_rule, from_or_to="to"),
        )

    @staticmethod
    def _branch_loading_rule(
        model: OptimalPowerFlowModel,
        l: int,
        t: datetime,
        from_or_to: Literal["from", "to"],
    ) -> InequalityExpression:
        branch = model.branches[l]
        bus_i = model.bus_names.index(branch.bus0)
        bus_k = model.bus_names.index(branch.bus1)

        y = {"from": model.y_f, "to": model.y_t}[from_or_to]

        def real_or_imag(re_or_im: Literal["re", "im"]) -> NumericExpression:
            trig = {"re": pyo.cos, "im": pyo.sin}[re_or_im]  # type: ignore
            return (
                model.voltage_magnitudes[bus_i, t]
                * abs(y[l, bus_i])
                * trig(model.voltage_angles[bus_i, t] + arg(y[l, bus_i]))
            ) - (
                model.voltage_magnitudes[bus_k, t]
                * abs(y[l, bus_k])
                * trig(model.voltage_angles[bus_k, t] + arg(y[l, bus_k]))
            )  # type: ignore

        apparent_power = model.voltage_magnitudes[bus_i, t] * pyo.sqrt(  # type: ignore
            real_or_imag("re") ** 2 + real_or_imag("im") ** 2  # type: ignore
        )
        return apparent_power <= model.branches[l].s_max_pu  # type: ignore

    def _add_bus_type_constraints(self) -> None:
        self.load_bus_reactive_power_constraint = pyo.Constraint(
            self.load_bus_index,
            self.time_index,
            rule=self._load_bus_reactive_power_rule,
        )
        self.fixed_voltage_magnitude_constraint = pyo.Constraint(
            self.generator_bus_index | self.slack_bus_index,  # type: ignore
            self.time_index,
            rule=self._fixed_voltage_magnitude_rule,
        )
        self.slack_bus_voltage_angle_constraint = pyo.Constraint(
            self.slack_bus_index,
            self.time_index,
            rule=self._slack_bus_voltage_angle_rule,
        )

    @staticmethod
    def _load_bus_reactive_power_rule(
        model: OptimalPowerFlowModel, bus_i: int, t: datetime
    ) -> EqualityExpression:
        return model.reactive_powers[bus_i, t] == model.load_reactive_powers[bus_i, t]  # type: ignore

    @staticmethod
    def _fixed_voltage_magnitude_rule(
        model: OptimalPowerFlowModel, bus_i: int, t: datetime
    ) -> EqualityExpression:
        return model.voltage_magnitudes[bus_i, t] == model.buses[bus_i].v_nom  # type: ignore

    @staticmethod
    def _slack_bus_voltage_angle_rule(
        model: OptimalPowerFlowModel, bus_i: str, t: datetime
    ) -> EqualityExpression:
        return model.voltage_angles[bus_i, t] == 0  # type: ignore
