import argparse
import kagglehub
import numpy as np
import struct


def download_mnist():
    """Download the MNIST dataset."""
    path = kagglehub.dataset_download("hojjatk/mnist-dataset")
    return path


def load_mnist(path):
    """Load the MNIST dataset from the path."""
    training_images_path = f"{path}/train-images-idx3-ubyte/train-images-idx3-ubyte"
    training_labels_path = f"{path}/train-labels-idx1-ubyte/train-labels-idx1-ubyte"
    test_images_path = f"{path}/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte"
    test_labels_path = f"{path}/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte"
    def read_images_labels(images_path, labels_path):
        with open(labels_path, "rb") as lbpath:
            magic, n = struct.unpack(">II", lbpath.read(8))
            labels = np.frombuffer(lbpath.read(), dtype=np.uint8)
        with open(images_path, "rb") as imgpath:
            magic, num, rows, cols = struct.unpack(">IIII", imgpath.read(16))
            images = np.frombuffer(imgpath.read(), dtype=np.uint8).reshape(len(labels), 784)
        return images, labels
    X_train, y_train = read_images_labels(training_images_path, training_labels_path)
    X_test, y_test = read_images_labels(test_images_path, test_labels_path)
    return X_train, y_train, X_test, y_test


def normalize_images(images):
    """Normalize the images to [0, 1]."""
    return images.astype(np.float32) / 255.0


def one_hot_encode(labels, num_classes=10):
    """One-hot encode the labels."""
    one_hot = np.zeros((labels.size, num_classes))
    one_hot[np.arange(labels.size), labels] = 1
    return one_hot


class NeuralNetwork:
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
    
    def relu(self, x):
        return np.maximum(0, x)
    
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        z1 = np.dot(X, self.W1) + self.b1
        a1 = self.relu(z1)
        self.a1 = a1  # Store for backpropagation
        z2 = np.dot(a1, self.W2) + self.b2
        y_hat = self.softmax(z2)
        return y_hat
    
    def celoss(self, y, y_hat):
        m = y.shape[0]
        log_likelihood = -np.log(y_hat[range(m), np.argmax(y, axis=1)])
        loss = np.sum(log_likelihood) / m
        return loss
    
    def backward(self, X, y, y_hat):
        m = y.shape[0]
        
        dz2 = y_hat - y
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        da1 = np.dot(dz2, self.W2.T)
        dz1 = da1 * (self.a1 > 0)
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        
    def save_weights(self, path):
        best_weights = {
            'W1': self.W1,
            'b1': self.b1,
            'W2': self.W2,
            'b2': self.b2
        }
        np.savez(path, **best_weights)
        
    def load_weights(self, path):
        weights = np.load(path)
        self.W1 = weights['W1']
        self.b1 = weights['b1']
        self.W2 = weights['W2']
        self.b2 = weights['b2']


def train(net, X_train, y_train, X_val, y_val, epochs, batch_size):
    """Train the neural network."""
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        # Mini-batch gradient descent
        for i in range(0, X_train.shape[0], batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            
            y_hat = net.forward(X_batch)
            loss = net.celoss(y_batch, y_hat)
            net.backward(X_batch, y_batch, y_hat)
            
            if i % 1000 == 0:
                print(f"Epoch {epoch}, Batch {i//1000}, Loss: {loss:.4f}")
        
        # val
        n_total = 0
        n_correct = 0
        for i in range(0, X_val.shape[0], batch_size):
            X_batch = X_val[i:i+batch_size]
            y_batch = y_val[i:i+batch_size]
            
            y_hat = net.forward(X_batch)
            loss = net.celoss(y_batch, y_hat)
            
            n_total += y_batch.shape[0]
            n_correct += np.sum(np.argmax(y_batch, axis=1) == np.argmax(y_hat, axis=1))
            
            if i % 1000 == 0:
                print(f"Epoch {epoch}, Val Batch {i//1000}, Loss: {loss:.4f}")
                
        val_acc = n_correct / n_total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            net.save_weights("best_model.npz")
            print(f"Epoch {epoch}: New best model saved with val accuracy {val_acc:.4f}")
        print(f"Epoch {epoch}, Val Accuracy: {n_correct / n_total:.4f}")
        
        
def test(net, X_test, y_test, batch_size):
    """Test the neural network."""
    n_total = 0
    n_correct = 0
    for i in range(0, X_test.shape[0], batch_size):
        X_batch = X_test[i:i+batch_size]
        y_batch = y_test[i:i+batch_size]
        
        y_hat = net.forward(X_batch)
        
        n_total += y_batch.shape[0]
        n_correct += np.sum(np.argmax(y_batch, axis=1) == np.argmax(y_hat, axis=1))
    
    print(f"Test Accuracy: {n_correct / n_total:.4f}")
    


if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    
    # Load the dataset
    path = download_mnist()
    X_train, y_train, X_test, y_test = load_mnist(path)
    
    # Preprocess the data
    X_train = normalize_images(X_train)
    X_test = normalize_images(X_test)
    y_train = one_hot_encode(y_train)
    y_test = one_hot_encode(y_test)
    
    # Split the validation set
    X_train, X_val = X_train[:50000], X_train[50000:]
    y_train, y_val = y_train[:50000], y_train[50000:]
    
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    # print(X_train[0], y_train[0])
    
    # Create the neural network
    net = NeuralNetwork(input_size=784, hidden_size=128, output_size=10, learning_rate=0.01)
    
    # Train the model
    train(net, X_train, y_train, X_val, y_val, epochs=16, batch_size=64)
    
    # Load the best model and test
    net.load_weights("best_model.npz")
    test(net, X_test, y_test, batch_size=64)
    