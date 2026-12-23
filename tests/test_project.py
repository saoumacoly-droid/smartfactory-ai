import json
import unittest
import joblib
import pandas as pd
import numpy as np
from src.data import ROOT, FEATURES, TARGET, generate
from src.train import split_data
from src.predict import score

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=pd.read_csv(ROOT/"data"/"synthetic_factory.csv")
        cls.bundle=joblib.load(ROOT/"artifacts"/"model.joblib")
        cls.metrics=json.loads((ROOT/"artifacts"/"metrics.json").read_text())

    def test_generator_reproducible(self):
        pd.testing.assert_frame_equal(generate(seed=42,machines=3,readings=5),
                                      generate(seed=42,machines=3,readings=5))
    def test_data_integrity(self):
        self.assertEqual(len(self.df),10800)
        self.assertEqual(self.df.machine_id.nunique(),90)
        self.assertFalse(self.df.isna().any().any())
        self.assertEqual(set(self.df[TARGET]),{0,1})
    def test_split_disjoint(self):
        tr,va,te=split_data(self.df)
        self.assertEqual(sum(map(len,(tr,va,te))),len(self.df))
        for a,b in [(tr,va),(tr,te),(va,te)]:
            self.assertTrue(set(a.machine_id).isdisjoint(b.machine_id))
    def test_inference(self):
        frame=self.df.head(10)
        result=score(frame,self.bundle)
        self.assertEqual(len(result),10)
        self.assertTrue(result.model_risk_score.between(0,1).all())
        self.assertNotIn(TARGET,result.columns)
        expected=np.where(self.bundle["model"].predict_proba(frame[FEATURES])[:,1]>=self.bundle["threshold"],"Review","Routine")
        self.assertEqual(list(result.review_flag),list(expected))
    def test_bad_inputs(self):
        for bad in [self.df.head(1).drop(columns="temperature_c"),
                    self.df.head(1).assign(temperature_c="oops"),
                    self.df.head(1).assign(machine_type="Unknown"),
                    self.df.head(1).assign(vibration_mm_s=99),
                    self.df.iloc[:0]]:
            with self.subTest(case=str(bad.shape)):
                with self.assertRaises(ValueError): score(bad,self.bundle)
    def test_saved_metrics(self):
        _,_,te=split_data(self.df)
        p=self.bundle["model"].predict_proba(te[FEATURES])[:,1]
        from src.train import evaluate
        recalculated=evaluate(te[TARGET],p,self.bundle["threshold"])
        self.assertEqual(recalculated["confusion_matrix"],self.metrics["test"]["confusion_matrix"])
        self.assertAlmostEqual(recalculated["average_precision"],self.metrics["test"]["average_precision"])

if __name__=="__main__": unittest.main()
