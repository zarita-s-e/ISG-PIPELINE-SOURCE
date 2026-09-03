import pyflakes.api
import pyflakes.reporter
import sys

class Reporter:
    def __init__(self):
        self.messages = []
    def unexpectedError(self, filename, msg):
        self.messages.append(f"{filename}: {msg}")
    def syntaxError(self, filename, msg, lineno, offset, text):
        self.messages.append(f"{filename}: {msg}")
    def flake(self, message):
        self.messages.append(str(message))

import os
reporter = Reporter()
for root, _, files in os.walk('Engine'):
    for file in files:
        if file.endswith('.py'):
            pyflakes.api.checkPath(os.path.join(root, file), reporter)

for msg in reporter.messages:
    if "undefined name" in msg:
        print(msg)
