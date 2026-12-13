import torch
import deepxde as dde
import pinnicle

# General parameters
hp = {}
hp["epochs"] = 5000

# NN
hp["num_neurons"] = 20 # changed depending on configuration: 5, 10, 20
hp["num_layers"] = 6 # changed depending on configuration: 2, 4, 6

# domain
hp["shapefile"] = "/Users/billy/Downloads/Helheim.exp"
hp["num_collocation_points"] = 4000 # kept same 

# physics 
hp["equations"] = {"SSA":{}} # kept same 

# data
issm = {}
issm["data_size"] = {"u":2000, "v":2000, "s":2000, "H":2000, "C":None} # kept this constant throughout 
issm["data_path"] = "/Users/billy/Downloads/Helheim.mat"
hp["data"] = {"ISSM":issm}

# create experiment
experiment = pinnicle.PINN(hp)
experiment.compile()

# Train
experiment.train()
