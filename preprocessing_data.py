import idx2numpy 
import numpy as np


def load_mnist_data():
    
    X_train = idx2numpy.convert_from_file('/Users/doanlong/Documents/Môn học/Học máy thống kê/BTTH2/data/train-images.idx3-ubyte')
    y_train = idx2numpy.convert_from_file('/Users/doanlong/Documents/Môn học/Học máy thống kê/BTTH2/data/train-labels.idx1-ubyte')
    X_test = idx2numpy.convert_from_file('/Users/doanlong/Documents/Môn học/Học máy thống kê/BTTH2/data/t10k-images.idx3-ubyte')
    y_test = idx2numpy.convert_from_file('/Users/doanlong/Documents/Môn học/Học máy thống kê/BTTH2/data/t10k-labels.idx1-ubyte')
    
    #(60000, 28, 28) -> (60000, 784)
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)
    
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    y_train = y_train.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)
    
    return X_train, y_train, X_test, y_test