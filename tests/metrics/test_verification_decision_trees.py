# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2019
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import logging
import unittest

import lightgbm
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from xgboost import XGBClassifier

from art.estimators.classification.lightgbm import LightGBMClassifier
from art.estimators.classification.scikitlearn import SklearnClassifier
from art.estimators.classification.xgboost import XGBoostClassifier
from art.metrics.verification_decisions_trees import (
    RobustnessVerificationTreeModelsCliqueMethod,
)
from art.utils import load_dataset
from tests.utils import master_seed

logger = logging.getLogger(__name__)

NB_TRAIN = 100
NB_TEST = 100


class TestMetricsTrees(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (x_train, y_train), (x_test, y_test), _, _ = load_dataset("mnist")

        cls.n_classes = 10
        cls.n_features = 28 * 28
        n_train = x_train.shape[0]
        n_test = x_test.shape[0]
        x_train = x_train.reshape((n_train, cls.n_features))
        x_test = x_test.reshape((n_test, cls.n_features))

        cls.x_train = x_train[:NB_TRAIN]
        cls.y_train = y_train[:NB_TRAIN]
        cls.x_test = x_test[:NB_TEST]
        cls.y_test = y_test[:NB_TEST]

    @classmethod
    def setUp(cls):
        master_seed(seed=42)

    def test_XGBoost(self):
        model = XGBClassifier(n_estimators=4, max_depth=6, objective="multi:softprob", eval_metric="merror")
        model.fit(self.x_train, np.argmax(self.y_train, axis=1))

        classifier = XGBoostClassifier(model=model, nb_features=self.n_features, nb_classes=self.n_classes)

        rt = RobustnessVerificationTreeModelsCliqueMethod(classifier=classifier, verbose=False)
        average_bound, verified_error = rt.verify(
            x=self.x_test, y=self.y_test, eps_init=0.3, nb_search_steps=10, max_clique=2, max_level=2
        )

        self.assertAlmostEqual(average_bound, second=0.03335742187499999, places=6)
        self.assertEqual(verified_error, second=0.99)

    def test_LightGBM(self):
        train_data = lightgbm.Dataset(self.x_train, label=np.argmax(self.y_train, axis=1))
        test_data = lightgbm.Dataset(self.x_test, label=np.argmax(self.y_test, axis=1))

        parameters = {
            "objective": "multiclass",
            "num_class": self.n_classes,
            "metric": "multi_logloss",
            "is_unbalance": "true",
            "boosting": "gbdt",
            "num_leaves": 5,
            "feature_fraction": 0.5,
            "bagging_fraction": 0.5,
            "bagging_freq": 0,
            "learning_rate": 0.05,
            "verbose": 0,
        }

        model = lightgbm.train(parameters, train_data, valid_sets=test_data, num_boost_round=2)

        classifier = LightGBMClassifier(model=model)

        rt = RobustnessVerificationTreeModelsCliqueMethod(classifier=classifier, verbose=False)
        average_bound, verified_error = rt.verify(
            x=self.x_test, y=self.y_test, eps_init=0.3, nb_search_steps=10, max_clique=2, max_level=2
        )

        self.assertEqual(average_bound, 0.047742187500000005)
        self.assertEqual(verified_error, 0.94)

    def test_GradientBoosting(self):
        model = GradientBoostingClassifier(n_estimators=4, max_depth=6)
        model.fit(self.x_train, np.argmax(self.y_train, axis=1))

        classifier = SklearnClassifier(model=model)

        rt = RobustnessVerificationTreeModelsCliqueMethod(classifier=classifier, verbose=False)
        average_bound, verified_error = rt.verify(
            x=self.x_test, y=self.y_test, eps_init=0.3, nb_search_steps=10, max_clique=2, max_level=2
        )

        self.assertAlmostEqual(average_bound, 0.0105, delta=0.0005)
        self.assertEqual(verified_error, 1.0)

    def test_RandomForest(self):
        model = RandomForestClassifier(n_estimators=4, max_depth=6)
        model.fit(self.x_train, np.argmax(self.y_train, axis=1))

        classifier = SklearnClassifier(model=model)

        rt = RobustnessVerificationTreeModelsCliqueMethod(classifier=classifier, verbose=False)
        average_bound, verified_error = rt.verify(
            x=self.x_test, y=self.y_test, eps_init=0.3, nb_search_steps=10, max_clique=2, max_level=2
        )

        self.assertEqual(average_bound, 0.016482421874999993)
        self.assertEqual(verified_error, 1.0)

    def test_ExtraTrees(self):
        model = ExtraTreesClassifier(n_estimators=4, max_depth=6)
        model.fit(self.x_train, np.argmax(self.y_train, axis=1))

        classifier = SklearnClassifier(model=model)

        rt = RobustnessVerificationTreeModelsCliqueMethod(classifier=classifier, verbose=False)
        average_bound, verified_error = rt.verify(
            x=self.x_test, y=self.y_test, eps_init=0.3, nb_search_steps=10, max_clique=2, max_level=2
        )

        self.assertEqual(average_bound, 0.053900390624999996)
        self.assertEqual(verified_error, 0.96)

    def _check_against_predictions(self, classifier, predictions, x, y):
        """
        With a negligible perturbation, exactly the correctly classified samples are robust.
        """
        rt = RobustnessVerificationTreeModelsCliqueMethod(classifier=classifier, verbose=False)
        verified = []
        for i in range(x.shape[0]):
            _, verified_error = rt.verify(
                x=x[[i]], y=y[[i]], eps_init=1e-6, nb_search_steps=1, max_clique=2, max_level=5
            )
            verified.append(verified_error == 0.0)

        self.assertTrue(np.any(predictions != y))
        np.testing.assert_array_equal(verified, predictions == y)

    def _get_data(self, nb_classes):
        # Different numbers of samples per class so that the initial predictions of the models are not balanced
        rng = np.random.default_rng(0)
        x = rng.random((400, 5), dtype=np.float32)
        y = np.digitize(x[:, 0] + x[:, 1] * x[:, 2] + 0.2 * rng.normal(size=400), [1.0, 1.3][: nb_classes - 1])
        return x[:300], y[:300], x[300:], y[300:]

    def test_scikitlearn_predictions(self):
        for nb_classes in [2, 3]:
            x_train, y_train, x_test, y_test = self._get_data(nb_classes)
            for model in [
                RandomForestClassifier(n_estimators=5, max_depth=3),
                ExtraTreesClassifier(n_estimators=5, max_depth=3),
                GradientBoostingClassifier(n_estimators=3, max_depth=3),
                GradientBoostingClassifier(n_estimators=3, max_depth=3, init="zero"),
            ]:
                with self.subTest(nb_classes=nb_classes, model=model):
                    model.fit(x_train, y_train)
                    self._check_against_predictions(
                        SklearnClassifier(model=model), model.predict(x_test), x_test, y_test
                    )

        model = GradientBoostingClassifier(n_estimators=3, init=RandomForestClassifier(n_estimators=2))
        model.fit(x_train, y_train)
        with self.assertRaises(NotImplementedError):
            RobustnessVerificationTreeModelsCliqueMethod(classifier=SklearnClassifier(model=model))

    def test_XGBoost_predictions(self):
        for nb_classes in [2, 3]:
            x_train, y_train, x_test, y_test = self._get_data(nb_classes)
            for params in [
                {"n_estimators": 3},
                {"n_estimators": 3, "num_parallel_tree": 3, "subsample": 0.5},
                {"n_estimators": 6, "booster": "dart", "rate_drop": 0.5},
                {"n_estimators": 30, "learning_rate": 1.0, "early_stopping_rounds": 2},
                {"n_estimators": 8, "learning_rate": 1.0, "min_child_weight": 15},  # some trees have no splits
            ]:
                with self.subTest(nb_classes=nb_classes, params=params):
                    model = XGBClassifier(max_depth=3, **params)
                    model.fit(x_train, y_train, eval_set=[(x_test, y_test)], verbose=False)
                    classifier = XGBoostClassifier(model=model, nb_features=x_train.shape[1], nb_classes=nb_classes)
                    self._check_against_predictions(classifier, model.predict(x_test), x_test, y_test)

    def test_LightGBM_predictions(self):
        for nb_classes in [2, 3]:
            x_train, y_train, x_test, y_test = self._get_data(nb_classes)
            for min_data_in_leaf in [10, 90]:  # some trees have no splits with 90
                with self.subTest(nb_classes=nb_classes, min_data_in_leaf=min_data_in_leaf):
                    params = {"objective": "multiclass", "num_class": nb_classes, "num_leaves": 5, "verbose": -1}
                    params["min_data_in_leaf"] = min_data_in_leaf
                    model = lightgbm.train(params, lightgbm.Dataset(x_train, label=y_train), num_boost_round=5)
                    predictions = np.argmax(model.predict(x_test), axis=1)
                    self._check_against_predictions(LightGBMClassifier(model=model), predictions, x_test, y_test)


if __name__ == "__main__":
    unittest.main()
