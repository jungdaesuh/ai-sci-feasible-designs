"""Static-analysis fixture that stays inert even if accidentally executed."""

import os


def forbidden_calls():
    os.system("echo blocked")
    eval("print('blocked')")
