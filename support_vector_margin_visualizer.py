"""Linear support vector machine trained by subgradient descent.

The SVM looks for the separating line with the widest margin.
Training minimises hinge loss plus an L2 penalty on the weight
vector, which is exactly the trade-off the C parameter controls.
"""

import math
import random


class LinearSVM:
    """Binary linear SVM for 2-D points with labels in {-1, +1}."""

    def __init__(self, c=1.0, learning_rate=0.01, epochs=300, seed=9):
        self.c = c
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.rng = random.Random(seed)
        self.w = [0.0, 0.0]
        self.b = 0.0

    def decision(self, point):
        """Signed distance-like score; sign gives the predicted class."""
        return self.w[0] * point[0] + self.w[1] * point[1] + self.b

    def predict(self, point):
        return 1 if self.decision(point) >= 0 else -1

    def fit(self, points, labels):
        """Minimise 0.5*||w||^2 + C * sum(hinge) by subgradient descent."""
        order = list(range(len(points)))
        for epoch in range(self.epochs):
            self.rng.shuffle(order)
            lr = self.learning_rate / (1 + epoch * 0.01)
            for i in order:
                x, y = points[i], labels[i]
                margin = y * self.decision(x)
                # Gradient of the regulariser always applies.
                grad_w = list(self.w)
                grad_b = 0.0
                if margin < 1:
                    # Hinge term is active: push the boundary away.
                    grad_w[0] -= self.c * y * x[0]
                    grad_w[1] -= self.c * y * x[1]
                    grad_b -= self.c * y
                self.w[0] -= lr * grad_w[0]
                self.w[1] -= lr * grad_w[1]
                self.b -= lr * grad_b
        return self

    def margin_width(self):
        """Geometric width of the margin: 2 / ||w||."""
        norm = math.hypot(*self.w)
        return 2.0 / norm if norm else float("inf")

    def support_vectors(self, points, labels):
        """Points inside or on the margin (y * decision <= 1)."""
        return [(p, y) for p, y in zip(points, labels)
                if y * self.decision(p) <= 1.0]

    def accuracy(self, points, labels):
        correct = sum(1 for p, y in zip(points, labels)
                      if self.predict(p) == y)
        return correct / len(points)


def make_data(seed=4):
    """Two linearly separable clouds of points."""
    rng = random.Random(seed)
    points, labels = [], []
    for _ in range(25):
        points.append((rng.gauss(2.0, 0.7), rng.gauss(2.0, 0.7)))
        labels.append(-1)
    for _ in range(25):
        points.append((rng.gauss(5.5, 0.7), rng.gauss(5.0, 0.7)))
        labels.append(1)
    return points, labels


def ascii_plot(svm, points, labels, width=46, height=16):
    """Plot points, marking support vectors in upper case."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    grid = [[" "] * width for _ in range(height)]
    # Shade the decision boundary band where |decision| is small.
    for row in range(height):
        for col in range(width):
            x = min(xs) + (max(xs) - min(xs)) * col / (width - 1)
            y = min(ys) + (max(ys) - min(ys)) * (height - 1 - row) / (height - 1)
            if abs(svm.decision((x, y))) < 0.35:
                grid[row][col] = ":"
    for point, label in zip(points, labels):
        col = int((point[0] - min(xs)) / (max(xs) - min(xs)) * (width - 1))
        row = int((point[1] - min(ys)) / (max(ys) - min(ys)) * (height - 1))
        is_support = label * svm.decision(point) <= 1.0
        symbol = ("P" if label == 1 else "N") if is_support else ("+" if label == 1 else "-")
        grid[height - 1 - row][col] = symbol
    return "\n".join("".join(row) for row in grid)


def main():
    points, labels = make_data()
    print("Support Vector Margin Visualizer")
    print("=" * 40)
    for c in (0.1, 1.0, 10.0):
        svm = LinearSVM(c=c).fit(points, labels)
        print(f"C={c:5.1f}  accuracy={svm.accuracy(points, labels):.2f}  "
              f"margin width={svm.margin_width():.2f}  "
              f"support vectors={len(svm.support_vectors(points, labels))}")
    svm = LinearSVM(c=1.0).fit(points, labels)
    print(f"\nBoundary: {svm.w[0]:.3f}*x + {svm.w[1]:.3f}*y + {svm.b:.3f} = 0")
    print("\nMap (+/- points, P/N support vectors, : boundary):")
    print(ascii_plot(svm, points, labels))


if __name__ == "__main__":
    main()
