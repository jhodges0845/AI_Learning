"""Decision trees: learn if/else rules by recursively splitting features."""

from sklearn.tree import DecisionTreeClassifier

from supervised.classification.base import ClassificationModel


class DecisionTreeModel(ClassificationModel):
    """Train a classification tree with optional depth regularization."""

    def __init__(self, max_depth=None, random_state=42):
        super().__init__(DecisionTreeClassifier(
            max_depth=max_depth, random_state=random_state
        ))
