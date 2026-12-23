import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

class DashboardTests(unittest.TestCase):
    def test_navigation_and_scoring(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=30).run()
        self.assertFalse(list(app.exception))
        self.assertEqual(app.metric[0].value,"18")
        app.sidebar.radio[0].set_value("Single machine").run()
        self.assertFalse(list(app.exception))
        app.button[0].click().run()
        self.assertFalse(list(app.exception))
        self.assertEqual(app.metric[0].label,"Model risk score")
        for page in ["Batch scoring","Model performance","Project notes"]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(list(app.exception),page)
        app.sidebar.radio[0].set_value("Fleet overview").run()
        app.checkbox[0].check().run()
        self.assertFalse(list(app.exception))

if __name__=="__main__": unittest.main()
