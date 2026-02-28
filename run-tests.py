import unittest, sys

loader = unittest.TestLoader()
suite = unittest.TestSuite()

for mod in ["unittests.ApiTests", "unittests.ModelTests", "unittests.LoggerTests"]:
    suite.addTests(loader.loadTestsFromName(mod))

runner = unittest.TextTestRunner(verbosity=2)
result = runner.run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
