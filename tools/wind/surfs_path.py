import os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ.get("SYNTH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../synth")) + "/tools"]
