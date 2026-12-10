#!/usr/bin/env python3
"""沙盘启动入口：python run.py serve / generate / acceptance。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transit_sandbox.cli import main

if __name__ == "__main__":
    main()
