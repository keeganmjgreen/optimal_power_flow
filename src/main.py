import pyomo.environ as pyo  # type: ignore
import pypsa
import typsa
from typsa.time_variation import TimestampSnapshots

from opf_model import OptimalPowerFlowModel


def main() -> None:
    # https://zenodo.org/records/7646728
    pypsa_network = pypsa.Network("data/networks/networks/elec_s_37.nc")
    pypsa_network.generators_t["p_max_pu"].clip(  # type: ignore
        upper=1, inplace=True
    )  # 1.0000000000000002 -> 1
    pypsa_network.lines = pypsa_network.lines[
        pypsa_network.lines.index != "3"
    ]  # Inf x,r and 0 g,b
    network = typsa.Network.from_pypsa_network(pypsa_network, TimestampSnapshots)
    # Formulating the optimization problem using Pyomo is too slow with many snapshots:
    network._pypsa_network.set_snapshots(network._pypsa_network.snapshots[:100])
    model = OptimalPowerFlowModel(network, v_mag_pu_min=0.9, v_mag_pu_max=1.1)
    opt = pyo.SolverFactory("gurobi")
    opt.solve(model)  # type: ignore


if __name__ == "__main__":
    main()
