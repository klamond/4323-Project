import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("terrain.csv")

print(df)

#X, Y, DSM are important, get those first

meshx, meshy = meshgrid(df['x_m']

plt.figure()
plt.imshow(W1.confidence.T,
           extent = (0, W1.x_dim, W1.y_dim, 0),
           interpolation = 'nearest',
           origin = 'lower',
           cmap = 'plasma',
           aspect = 'equal')
plt.colorbar(label = 'Confidence')
plt.title('Confidence Function (pixelated)')
plt.xlabel('X-Position')
plt.ylabel('Y-Position')
plt.show()
