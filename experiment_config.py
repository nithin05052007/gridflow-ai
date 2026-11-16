"""Shared, predeclared experiment settings for reproducible model comparisons."""

# These complete branch topologies are kept out of GNN and baseline training.
# The set is selected before inspecting the new test scores and covers lines and
# transformers in different parts of the IEEE 14-bus network.
HELDOUT_OUTAGE_CODE_INDEX = (0, 4, 8, 12, 15, 19)

# Multiple initializations are used to report seed variability.
MODEL_SEEDS = (42, 123, 456)
PREDICTION_TEST_POINTS = 200
CONTROLLER_TEST_POINTS = 200
CONTROLLER_EVAL_SEEDS = (101, 202, 303)
CONTROLLER_EVAL_EPISODES_PER_SEED = 50
