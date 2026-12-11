import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

class BP(nn.Modules):

    def __init__(self, size, activation = nn.ReLU):
        super.__init__()
        self.sizes = size
        self.act = activation
        self.L = len(size) - 1

        layers = []
        for l in range(self.L):
            layers.append(nn.Linear(size[l], size[l+1]))
            layers.append(self.act)
        
        self.network = nn.Sequential(*layers)

    def predict(self, x_input):
        yhat = self.network(x_input)
        return yhat
    
    def energy(yhat, target):
        return F.mse_loss(yhat, target, reduction='mean')

    def trainning(self, x_input, target, T_loop):
        
        self.opt = torch.optim.Adam(self.network.parameters(), lr=1e-3)

        for i in range(T_loop):
            self.predict(x_input)
            e = self.energy(target)
            
            self.opt.zero_grad()
            e.backward()
            self.opt.step()
