import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("sim", "scene_tools", "ros2_ws/src/socialnav_ros"):
    sys.path.insert(0, os.path.join(ROOT, folder))
