import matplotlib.pyplot as plt
import matplotlib.image as mpimg

heatmap_img = mpimg.imread('klvarr2.png')
fig, ax = plt.subplots(figsize=(12, 10))
ax.imshow(heatmap_img)
ax.set_title(f"Image shape: {heatmap_img.shape[:2]} (H, W)")
plt.show()