import numpy as np
import matplotlib.pyplot as plt
import scienceplots
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# had to re-run under experiment.train(display_every=5) to get history loss

losses = np.array(losshistory.loss_train)
steps = np.array(losshistory.steps)
steps = steps - steps[0]

# physical loss
physics_loss = losses[:, 0] + losses[:, 1]

# observational loss/data-misfit 
data_loss = (losses[:, 2] + losses[:, 3] + losses[:, 4] + losses[:, 5])

# both of these can be found on PINNICLE documentation 

plt.style.use(['science', 'nature'])
fig, ax = plt.subplots(figsize=(10,3))
ax.semilogy(steps, physics_loss, label='Physical Residuals')
ax.semilogy(steps, data_loss, label='Data Misfit')
ax.grid(False)

# insets
axins = inset_axes(ax, width="40%", height="40%", loc="upper right")
mask = steps >= 4890
axins.semilogy(steps[mask], physics_loss[mask])
axins.semilogy(steps[mask], data_loss[mask])

# stop overlap with the main fig 
axins.set_xlim(4890, 5003)
plt.grid(False)

ax.set_ylabel('Loss')
ax.set_xlabel('Epoch')
ax.set_title('6x20')
plt.savefig('6x20.png', dpi=1000)
plt.show()

# repeated for all architectures 
