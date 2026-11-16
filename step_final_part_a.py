"""Build the IEEE 14-bus branch registry for an isolated results run."""

import pickle
from copy import deepcopy

import pandas as pd
import numpy as np
import pandapower as pp
import pandapower.topology as top
import networkx as nx

from project_paths import GRID_DIR, RESULTS_DIR


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(GRID_DIR / "net_case14.pkl", "rb") as stream:
        template = pickle.load(stream)

    rows = []
    code_index = 0
    for branch_type, table_name, from_col, to_col in (
        ("Line", "line", "from_bus", "to_bus"),
        ("Transformer", "trafo", "hv_bus", "lv_bus"),
    ):
        table = getattr(template, table_name)
        for idx, branch in table.iterrows():
            net = deepcopy(template)
            getattr(net, table_name).at[idx, "in_service"] = False
            try:
                pp.runpp(net, numba=True, verbose=False)
                voltages = net.res_bus["vm_pu"].to_numpy(dtype=float)
                if np.isfinite(voltages).all():
                    status = "Solved"
                    note = "AC power flow converged with finite bus voltages after branch removal."
                else:
                    graph = top.create_nxgraph(net, respect_switches=True)
                    status = "Islanded" if nx.number_connected_components(graph) > 1 else "NotSolved"
                    note = f"Power flow returned non-finite bus voltages; topology status: {status}."
            except Exception as exc:
                graph = top.create_nxgraph(net, respect_switches=True)
                status = "Islanded" if nx.number_connected_components(graph) > 1 else "NotSolved"
                note = f"Power flow did not converge ({type(exc).__name__}); topology status: {status}."

            from_bus = int(branch[from_col])
            to_bus = int(branch[to_col])
            rows.append({
                "Code_Index": code_index,
                "Pandapower_Index": int(idx),
                "Branch_Type": branch_type,
                "From_Bus_0based": from_bus,
                "To_Bus_0based": to_bus,
                "From_Bus_1based": from_bus + 1,
                "To_Bus_1based": to_bus + 1,
                "Bus_Pair": f"{from_bus + 1}-{to_bus + 1}",
                "Status_After_Removal": status,
                "Notes": note,
            })
            code_index += 1

    output = RESULTS_DIR / "branch_table.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} branch records to {output}")


if __name__ == "__main__":
    main()

