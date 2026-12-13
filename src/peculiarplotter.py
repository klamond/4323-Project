import matplotlib.pyplot as plt
import numpy as np

# effect of variance on camera footprint

xmin = 0
xmax = 5
v = np.linspace(xmin, xmax, 200)

sref = [0.5,1,1.5,2] #want more than 68% of our estimates to be within 1 meter
pose_mod = [[np.exp(-0.5*i/s**2) for i in v] for s in sref] # 1 is the reference variance (sigma^2 = 1, sigma = 1), .5 taken from the gaussian pdf
colors = ['red', 'orange', 'yellow', 'blue']
style = ['--','-','--','--']

fig, ax = plt.subplots()
for s in range(len(sref)):
    ax.plot(v, pose_mod[s], label = f'$\sigma_r={sref[s]}$',linestyle = style[s])#, color = colors[s])
ax.set_xlabel('$V_{sum}$')
ax.set_ylabel('Confidence Multiplier')
ax.legend()
ax.set_xbound(xmin, xmax)
fig.savefig("multiplier.png",dpi=300)


plt.show()


