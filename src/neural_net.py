#Small feed-forward neural network for predicting shot makes, built with PyTorch.
#Claude Code assisted in generating this code, checked for understanding and correctness.

import torch
import copy
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


"""
Here we build a class to represent the nueral network we are constructing. A blueprint. This is a small feed-forward neural network,
and it is kept small to nicely adjust to the project we are wokring on with basketball shots. With only about 
85,000 shots, using a bigger network may find trouble with noise meorization as opposed to learnable interactions.

explained here to limit in class comments:
netowrk follows the follwoing:
    input -> hidden layers (Linear, ReLU, Dropout) -> one output per shot

init is the setup, it builds the layers and then stroes them inside the object as (self.)layers
"""

class ShotNet(nn.Module):
    def __init__(self, n_inputs, hidden_sizes=(64, 32), dropout=0.3):
        #n_inputs is number of feature columns
        #hidden_sizes is nuerons in each hidden layer
        #dropout is the fraction of nuerons switched off at random during trianing

        super().__init__() # nn.Module sets up trakcing system so that pytorch can track weights

        layers = []
        size_in = n_inputs
        for size_out in hidden_sizes:
            layers.append(nn.Linear(size_in, size_out)) #weighted sums
            layers.append(nn.ReLU()) #lets the network learn interactions
            layers.append(nn.Dropout(dropout)) #regularization: randomly drop neurons while training
            size_in = size_out #the next layer's input is this layer's output

        #final layer, a raw score per shot
        layers.append(nn.Linear(size_in, 1))
        self.layers = nn.Sequential(*layers)
    
    #run batch of shots through network, return one raw score per shot
    def forward(self, x):
        return self.layers(x).squeeze(1)
    
#feature and outcome arrays wrapped into Dataloader to serve batches of shots of 512, as opposed to 85k
#shuffle true for shors to come in random order each epoch to not learn from order of data (false to evaluate)
def make_loader(X, y, batch_size=512, shuffle=True):
    dataset = TensorDataset(torch.tensor(X,dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

#identify the average loss over every shot in loader
#used after each epoch to score the network on training and val (February) shots.
def average_loss(model, loader, loss_fn):
    model.eval()
    total_loss, total_shots = 0.0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            batch_loss = loss_fn(model(X_batch), y_batch).item() #average loss for batch
            total_loss += batch_loss * len(y_batch) #weight by batch size (the last batch is smaller, change so it doesn't disproportinaltey effect results)
            total_shots += len(y_batch)
    return total_loss / total_shots #true average over every shot


#the following training sequence gets structure from class homework trianing functions
#train with the Adam optimizer and early stopping. Returns the best model and a per-epoch history.
#patience is how many epochs in a row February loss may fail to improve before training stops.
def train_network(model, train_loader, val_loader, learning_rate=1e-4, max_epochs=100, patience=3, seed=0):
    
    torch.manual_seed(seed)

    # Adam adjusts every weight a little after each batch to reduce the loss
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # log loss for raw scores and applies sigmoid internally, so it's the same metric as our evaluation
    loss_fn = nn.BCEWithLogitsLoss()

    history = []
    best_val_loss = float("inf") #first epoch always counts as best
    best_weights = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        model.train() #training mode, dropout switched on
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        #measure the loss on training and February shots after this epoch
        train_loss = average_loss(model, train_loader, loss_fn)
        val_loss = average_loss(model, val_loader, loss_fn)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        #early stopping logic, keep the best weights, stop when February stops improving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict()) #save a full copy of the current weights
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_weights) #the best epoch, not the last one
    return model, history

#provide sigmoid probability for each shot in X
def predict_probability(model, X):
    model.eval()
    with torch.no_grad():
        raw_scores = model(torch.tensor(X, dtype=torch.float32))
        return torch.sigmoid(raw_scores).numpy()