import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import random
import tensorflow as tf
from tensorflow import keras
#from nnfs.datasets import spiral_data
import numpy as np
#import nnfs
#nnfs.init()
import matplotlib.pyplot as plt
#X,y = spiral_data(samples=100, classes=3)
#plt.scatter(X[:,0], X[:,1], c=y, cmap='brg')
#plt.show()

fashion_mnist = keras.datasets.fashion_mnist
(X_train_full,y_train_full),(X_test , y_test) = fashion_mnist.load_data()

X_train = X_train_full.reshape(X_train_full.shape[0],-1).astype("float32")/255.0
X_test=X_test.reshape(X_test.shape[0],-1).astype("float32")/255.0
X=X_train
y=y_train_full.copy()
class Layer_Dense:
    def __init__(self,n_inputs,n_neurons,weight_regularizer_l1=0,
                 weight_regularizer_l2=0,bias_regularizer_l1=0,
                 bias_regularizer_l2=0,):
        self.weights=.01*np.random.randn(n_inputs,n_neurons)
        self.biases= np.zeros((1,n_neurons))
        #setting regularization strength
        self.weight_regularizer_l1 = weight_regularizer_l1
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.bias_regularizer_l2 = bias_regularizer_l2


     #forward pass 
    def forward(self,inputs):
        self.inputs = inputs
        self.output = np.dot(inputs,self.weights)  + self.biases


    #Backward Pass
    def backward(self,dvalues):
        #gradients and parameters
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues,axis=0,keepdims=True) 
        #Gradient on regularization
        if self.weight_regularizer_l1 > 0:
            dL1 = np.ones_like(self.weights)
            dL1[self.weights < 0] = -1
            self.dweights += self.weight_regularizer_l1 * dL1

        if self.weight_regularizer_l2 > 0:
            self.dweights += self.weight_regularizer_l2 * self.weights

        if self.bias_regularizer_l1 > 0:
            dL1 = np.ones_like(self.biases)
            dL1[self.biases < 0] = -1
            self.dbiases += self.bias_regularizer_l1 * dL1

        if self.bias_regularizer_l2 > 0:
            self.dbiases += self.bias_regularizer_l2 * self.dbiases   


        self.dinputs = np.dot(dvalues,self.weights.T)

class Layer_Dropout:
    def __init__(self , rate):
        self.rate = 1 - rate
    def forward(self,inputs):
        self.inputs = inputs 
        self.binary_mask = np.random.binomial(1, self.rate , size = inputs.shape)/ self.rate
        self.output = inputs * self.binary_mask  

    def backward(self , dvalues):
        self.dinputs = dvalues * self.binary_mask   

#SOFTMAX FUNCTION
class Activation_Softmax:
    #Forward pass
    def forward(self,inputs):
        exp_values=np.exp(inputs-np.max(inputs,axis=1 , keepdims=True))
        probabilities=exp_values / np.sum(exp_values,axis=1,keepdims=True)
        self.output = probabilities


#ReLU Function
class Activation_ReLU:
    def forward(self,inputs):
       self.inputs= inputs
       self.output = np.maximum(0,inputs)
    

    def backward (self,dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs<=0] = 0


class Activation_Softmax_Loss_CategoricalCrossentropy:
    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_CategoricalCrossentropy()


    #forward pass
    def forward(self,inputs,y_true):
        self.activation.forward(inputs)
        self.output= self.activation.output
        return self.loss.calculate(self.output,y_true)
    

    def backward(self,dvalues,y_true):
        samples= len(dvalues)
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true,axis = 1)
        self.dinputs = dvalues.copy()
        self.dinputs[range(samples),y_true] -=1   
        self.dinputs = self.dinputs/ samples




#Loss Function
class Loss:
    def regularization_loss(self,layer):
        regularization_loss = 0
        if layer.weight_regularizer_l1 > 0:
            regularization_loss += layer.weight_regularizer_l1 * np.sum(np.abs(layer.weights))
        if layer.weight_regularizer_l2 > 0:
            regularization_loss += layer.weight_regularizer_l2 * np.sum(layer.weights*layer.weights) 


        if layer.bias_regularizer_l1 > 0:
            regularization_loss += layer.bias_regularizer_l1 * np.sum(np.abs(layer.biases))     
        if layer.bias_regularizer_l2 > 0:
            regularization_loss += layer.bias_regularizer_l2 * np.sum(layer.biases*layer.biases) 

        return regularization_loss



    def calculate (self,output,y):
        sample_losses = self.forward(output,y)
        data_loss = np.mean(sample_losses)

        return data_loss
    
#here by using particularly CCEL because we're dealing with spiral or bunch of data where we want to separate the mixed data
class Loss_CategoricalCrossentropy(Loss):
    def forward(self,y_pred,y_true):
        samples = len(y_pred)
        y_pred_clipped = np.clip(y_pred,1e-7,1- 1e-7)
        if len(y_true.shape)   ==   1:
            correct_confidences = y_pred_clipped[
                range(samples),
                y_true
                ]
        elif len(y_true.shape) == 2:
            correct_confidences=np.sum(y_pred_clipped*y_true,axis=1)

        negative_log_likelihoods = -np.log(correct_confidences)  
        return negative_log_likelihoods  

#Adagrad optimizers
class Optimizer_Adagrad:
    def __init__(self, learning_rate=1., decay=0., epsilon=1e-7):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon

    #call once before any parameter updates
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * \
            (1. / (1. + self.decay * self.iterations))

    def update_params(self,layer):
        if not hasattr (layer,'weight_cache'):
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_cache = np.zeros_like(layer.biases)
            
        layer.weight_cache += layer.dweights**2
        layer.bias_cache  += layer.dbiases**2

        layer.weights += -self.current_learning_rate * \
            layer.dweights / \
            (np.sqrt(layer.weight_cache) + self.epsilon)
        layer.biases +=  -self.current_learning_rate * \
             layer.dbiases / \
             (np.sqrt(layer.bias_cache) + self.epsilon) 

    def post_update_params(self):
        self.iterations +=1          
        
class Optimizer_Adam:
    def __init__(self,learning_rate = 0.001 , decay=0., epsilon=1e-7, beta_1=0.9, beta_2=0.999):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.beta_1 = beta_1
        self.beta_2 = beta_2

    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (1. / (1. + self.decay*self.iterations))

    def update_params(self,layer):
        if not hasattr(layer,'weight_cache'):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.weight_cache = np.zeros_like(layer.weights) 
            layer.bias_momentums = np.zeros_like(layer.biases) 
            layer.bias_cache = np.zeros_like(layer.biases)    

        layer.weight_momentums = self.beta_1 * layer.weight_momentums + (1 - self.beta_1)* layer.dweights
        layer.bias_momentums = self.beta_1 * layer.bias_momentums + (1 - self.beta_1)* layer.dbiases

        weight_momentums_corrected = layer.weight_momentums / (1 - self.beta_1 **(self.iterations+1))
        bias_momentums_corrected = layer.bias_momentums / (1 - self.beta_1 ** (self.iterations + 1))

        layer.weight_cache = self.beta_2 * layer.weight_cache + (1 - self.beta_2) * layer.dweights ** 2
        layer.bias_cache = self.beta_2 * layer.bias_cache + (1 - self.beta_2) * layer.dbiases ** 2

        weight_cache_corrected = layer.weight_cache / (1 - self.beta_2 **(self.iterations+1))
        bias_cache_corrected = layer.bias_cache / (1 - self.beta_2 **(self.iterations+1))

        layer.weights+= -self.current_learning_rate * weight_momentums_corrected / (np.sqrt(weight_cache_corrected)+ self.epsilon)
        layer.biases+= -self.current_learning_rate * bias_momentums_corrected / (np.sqrt(bias_cache_corrected)+ self.epsilon)

    def post_update_params(self):
        self.iterations += 1
        







#implementing all the function on here...
#first creating the instance of every class....
#X,y = spiral_data(samples=1000,classes=3)

dense1=Layer_Dense(784,64, weight_regularizer_l2= 5e-4 , bias_regularizer_l2= 5e-4)
Activation1= Activation_ReLU()        #to increase the non linearity of the function 
dropout1 = Layer_Dropout(0.1)
dense2 = Layer_Dense(64,10)             #10 is the no of neuron from the first dense layer and second is for the next layer

loss_activation  = Activation_Softmax_Loss_CategoricalCrossentropy()
optimizer=Optimizer_Adam( learning_rate=0.009,decay=5e-7)

#forward  pass 
for epoch in range(10001):
    dense1.forward(X)
    Activation1.forward(dense1.output)
    dropout1.forward(Activation1.output)

    dense2.forward(dropout1.output)

    data_loss= loss_activation.forward(dense2.output,y)
    regularization_loss =( loss_activation.loss.regularization_loss(dense1) +
                          loss_activation.loss.regularization_loss(dense2))

    
    loss = data_loss + regularization_loss

    predictions=np.argmax(loss_activation.output,axis=1)
    if len(y.shape)==2:
        y_true= np.argmax(y, axis=1)
    else:
        y_true = y
    accuracy = np.mean(predictions ==  y_true)
    


    if not epoch % 100:
        print(f'epoch: {epoch},'  +
              f'acc: {accuracy:.3f} ,'  +
              f'loss: {loss:.3f}' +
              f' lr:{optimizer.current_learning_rate}')
    #backward pass
    loss_activation.backward(loss_activation.output,y)
    dense2.backward(loss_activation.dinputs)
    dropout1.backward(dense2.dinputs)
    Activation1.backward(dropout1.dinputs)
    dense1.backward(Activation1.dinputs)

    optimizer.pre_update_params()
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    optimizer.post_update_params() 

class_names = ["T-shirt/top" , "Trouser" , "Pullover" , "dress", "Coat",
              "Sandal","shirt" , "Sneaker" ,  "Bag" , "Ankle Boot"]
num_sample = 10
indices = random.sample(range(len(X_test)), num_sample)
random_images = X_test[indices]
random_labels = y_test[indices]



#X_test ,y_test = spiral_data(samples=100, classes=3)
dense1.forward(random_images)
Activation1.forward(dense1.output)
#dropout1.forward(Activation1.output)
dense2.forward(Activation1.output)
loss = loss_activation.forward(dense2.output, y_test)

predictions = np.argmax(loss_activation.output ,axis =1)
if len(y_test.shape) == 2:
    y_test_labels = np.argmax(y_test , axis=1)
else:
    y_test_labels = y_test
accuracy = np.mean(predictions == y_test_labels) 
print(f'validation,acc : {accuracy:.3f},loss:{loss:.3f}')

plt.figure(figsize=(15,5))
for i in range(num_sample):
    plt.subplot(2, 5, i+1)
    plt.imshow(random_images[i].reshape(28, 28), cmap='gray')
    plt.title(f"True: {class_names[random_labels[i]]}\nPred: {class_names[predictions[i]]}")
    plt.axis('off')

plt.tight_layout()
plt.show()