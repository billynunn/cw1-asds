import numpy as np
import matplotlib.pyplot as plt

# spatial C maps 

plt.style.use(['science', 'nature'])

# model data
md = experiment.model_data
# coordinates for C
obs_xy = np.asarray(md.X["C"])
# predicted C
pred = experiment.predict(obs_xy)
C = np.asarray(pred["C"]).flatten()

# actual figure
fig, ax = plt.subplots(figsize=(6, 5))
contour = ax.tricontourf(obs_xy[:, 0], obs_xy[:, 1], C, levels = 20, cmap="viridis") # 20 best for this data (10 too coarse and 30 is too much)
fig.colorbar(contour, ax=ax, label="Friction Coefficient")
ax.set_xlabel("Longitude (m)")
ax.set_ylabel("Latitude (m)")
ax.set_title("6x20")
ax.text(0.98, 0.98, "RMSE = 2092.34", transform=ax.transAxes, ha="right", va="top", fontsize=8)
plt.tight_layout()
plt.savefig('6x20basal.png', dpi=1000)
plt.show()
