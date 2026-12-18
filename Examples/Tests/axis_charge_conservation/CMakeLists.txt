# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_rz_axis_charge_conservation  # name
    RZ  # dims
    1  # nprocs
    inputs_test_rz_axis_charge_conservation  # inputs
    analysis.py  # analysis
    OFF  # checksum
    OFF  # dependency
)
