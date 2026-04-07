import numpy as np
from tqdm import tqdm

class LogisticRegression:
    def __init__(self, learning_rate, epochs):
        self.learning_rate = learning_rate
        self.epochs = epochs

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X_train, y_train):
            self.n_samples, self.n_features = X_train.shape
            self.weights = np.zeros((self.n_features, 1))
            self.bias = 0
            
            progress_bar = tqdm(range(self.epochs), desc="Training progress")
            
            for epoch in progress_bar:
                y_predict = self.sigmoid(X_train @ self.weights + self.bias)
                
                dw = (1 / self.n_samples) * (X_train.T @ (y_predict - y_train))
                db = (1 / self.n_samples) * np.sum(y_predict - y_train)
                
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db
                
                if epoch % 10 == 0:
                    loss = -np.mean(y_train * np.log(y_predict + 1e-9) + (1 - y_train) * np.log(1 - y_predict + 1e-9))
                    progress_bar.set_postfix({"loss": f"{loss:.4f}"})
            
    def predict(self, X_test):
        y_predict = self.sigmoid(X_test @ self.weights + self.bias)
        y_predict = np.where(y_predict >= 0.5, 1, 0)
        return y_predict 
    
    def evaluate(self, y_test, y_predict):
        y_test = y_test.flatten()
        y_predict = y_predict.flatten()
        
        tp = np.sum((y_test == 1) & (y_predict == 1))
        tn = np.sum((y_test == 0) & (y_predict == 0))
        fp = np.sum((y_test == 0) & (y_predict == 1))
        fn = np.sum((y_test == 1) & (y_predict == 0))
        
        accuracy = (tp + tn) / len(y_test)
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-9)
        
        return accuracy, precision, recall, f1_score
    

class SoftmaxRegression:
    def __init__(self, learning_rate, epochs, n_classes):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.n_classes = n_classes
        self.weights = None
        self.bias = None

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def to_one_hot(self, y):
        n_samples = len(y)
        one_hot = np.zeros((n_samples, self.n_classes))
        one_hot[np.arange(n_samples), y.flatten()] = 1
        return one_hot

    def fit(self, X_train, y_train):
        n_samples, n_features = X_train.shape
        self.weights = np.zeros((n_features, self.n_classes))
        self.bias = np.zeros((1, self.n_classes))
        
        y_one_hot = self.to_one_hot(y_train)
        
        progress_bar = tqdm(range(self.epochs), desc="Training Softmax")
        for epoch in progress_bar:
            z = X_train @ self.weights + self.bias
            y_predict = self.softmax(z)
            
            error = y_predict - y_one_hot
            dw = (1 / n_samples) * (X_train.T @ error)
            db = (1 / n_samples) * np.sum(error, axis=0, keepdims=True)
            
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            if epoch % 10 == 0:
                loss = -np.mean(np.sum(y_one_hot * np.log(y_predict + 1e-9), axis=1))
                progress_bar.set_postfix({"loss": f"{loss:.4f}"})

    def predict(self, X_test):
        z = X_test @ self.weights + self.bias
        y_predict = self.softmax(z)
        return np.argmax(y_predict, axis=1).reshape(-1, 1)

    def evaluate(self, y_test, y_predict):
        y_test = y_test.flatten()
        y_predict = y_predict.flatten()
        
        accuracy = np.mean(y_test == y_predict)
        
        precisions, recalls = [], []
        for c in range(self.n_classes):
            tp = np.sum((y_test == c) & (y_predict == c))
            fp = np.sum((y_test != c) & (y_predict == c))
            fn = np.sum((y_test == c) & (y_predict != c))
            
            precisions.append(tp / (tp + fp + 1e-9))
            recalls.append(tp / (tp + fn + 1e-9))
            
        precision = np.mean(precisions)
        recall = np.mean(recalls)
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-9)
        
        return accuracy, precision, recall, f1_score