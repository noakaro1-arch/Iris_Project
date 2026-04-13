import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

# טעינת נתונים
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# אימון מודל שיוצר גרף התכנסות
model = MLPClassifier(max_iter=300, random_state=42)
model.fit(X_train, y_train)

# 1. יצירת גרף התכנסות ושמירה
plt.figure()
plt.plot(model.loss_curve_)
plt.title('Convergence Graph - Loss Reduction')
plt.xlabel('Iterations')
plt.ylabel('Error (Loss)')
plt.savefig('convergence_graph.png') # הקובץ יישמר בתיקייה שלך!
print("Success: convergence_graph.png created.")

# 2. יצירת מטריצת מבוכה ושמירה
plt.figure()
cm = confusion_matrix(y_test, model.predict(X_test))
sns.heatmap(cm, annot=True, cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png') # הקובץ יישמר בתיקייה שלך!
print("Success: confusion_matrix.png created.")