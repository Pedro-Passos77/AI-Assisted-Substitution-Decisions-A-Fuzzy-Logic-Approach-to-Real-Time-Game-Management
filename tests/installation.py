"""Load the analytical modules without replaying any matches."""
from metric_calculator import pass_graph
from fuzzy_system import motor
from common import function

motor.configure()
assert len(motor.order)==17 and len(motor.role_map())==4
assert callable(function(pass_graph, 'preprocess'))
assert callable(function(pass_graph, 'pass_graph'))
print("OK: graph features and 17 fuzzy rules loaded.")
