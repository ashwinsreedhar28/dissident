"""Compatibility entrypoint; implementation lives in abliteration/chat.py."""
import importlib
import sys

implementation = importlib.import_module('abliteration.chat')
if __name__ == '__main__':
    implementation.main()
else:
    sys.modules[__name__] = implementation
