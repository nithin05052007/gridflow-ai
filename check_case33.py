import pandapower.networks as pn
net33 = pn.case33bw()
print("IEEE 33-Bus System Summary:")
print("  Buses:", len(net33.bus))
print("  Lines:", len(net33.line))
print("  Switches:", len(net33.switch))
print("  Loads:", len(net33.load))
print("  Total active load MW:", net33.load["p_mw"].sum())
print("  Total reactive load MVAr:", net33.load["q_mvar"].sum())
