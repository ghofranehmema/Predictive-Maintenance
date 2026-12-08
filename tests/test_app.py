import unittest
import json
from pathlib import Path
from app.logic import load_data, load_model, predict_one

ROOT = Path(__file__).resolve().parents[1]

class PredictiveMaintenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.model, cls.meta = load_model()
        cls.experiments = json.loads((ROOT / 'artifacts' / 'experiment_results.json').read_text(encoding='utf-8'))

    def test_dataset_shape_and_target(self):
        self.assertEqual(self.data.shape, (10000, 14))
        self.assertEqual(int(self.data['Machine failure'].sum()), 339)

    def test_selected_artifact_is_loadable(self):
        self.assertEqual(self.meta['model_name'], self.experiments['selected_model'])
        self.assertAlmostEqual(self.meta['threshold'], self.experiments['threshold'])
        self.assertEqual(len(self.meta['feature_columns']), 6)

    def test_three_models_and_three_strategies_were_evaluated(self):
        self.assertEqual({x['model'] for x in self.experiments['models']}, {'Régression logistique', 'Random Forest', 'SVM RBF'})
        self.assertEqual({x['strategy'] for x in self.experiments['models']}, {'sans équilibrage', 'class_weight', 'SMOTENC'})
        self.assertEqual(len(self.experiments['models']), 9)

    def test_each_configuration_contains_confusion_matrix_and_curves(self):
        for row in self.experiments["models"]:
            matrix = row["confusion_matrix"]
            self.assertEqual(sum(sum(line) for line in matrix), 2000)
            self.assertIn("roc_curve", row)
            self.assertIn("pr_curve", row)
            self.assertGreater(len(row["roc_curve"]["fpr"]), 1)
            self.assertGreater(len(row["pr_curve"]["recall"]), 1)

    def test_metrics_are_present_and_valid(self):
        required = {'accuracy','precision','recall','f1','f2','roc_auc','pr_auc','balanced_accuracy','specificity','mcc','tn','fp','fn','tp'}
        self.assertTrue(required.issubset(self.experiments['selected_metrics']))
        m = self.experiments['selected_metrics']
        self.assertEqual(m['tn'] + m['fp'] + m['fn'] + m['tp'], 2000)

    def test_single_prediction_is_valid_score(self):
        score = predict_one(self.model, 'M', 300.0, 310.0, 1500, 40.0, 100)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

if __name__ == '__main__':
    unittest.main()
