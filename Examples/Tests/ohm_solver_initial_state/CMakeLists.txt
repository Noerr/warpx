# Add tests (alphabetical order) ##############################################
#

add_warpx_test(
    test_2d_ohm_solver_initial_state  # name
    2  # dims
    1  # nprocs
    inputs_test_2d_ohm_solver_initial_state  # inputs
    "analysis.py"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)

add_warpx_test(
    test_2d_ohm_solver_initial_state_split_field  # name
    2  # dims
    1  # nprocs
    "inputs_test_2d_ohm_solver_initial_state warpx.B_external_grid='0 0 0' hybrid_pic_model.add_external_fields=1 external_vector_potential.fields=a external_vector_potential.a.Az_external_grid_function(x,y,z)='-B0*x' boundary.field_lo='pec periodic' boundary.field_hi='pec periodic' boundary.particle_lo='reflecting periodic' boundary.particle_hi='reflecting periodic' max_step=1 diag1.intervals=1"  # inputs
    "analysis.py --x-max 0.3 --field-tol 1e-3 --flow-tol 1e-4"  # analysis
    "analysis_default_regression.py --path diags/diag1/"  # checksum
    OFF  # dependency
)
