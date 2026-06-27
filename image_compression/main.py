import os
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from PIL import Image

#AmirMohammad_CheshmBerah

def compression(image, k):
    image_np = np.array(image) #shape: (row, column, 3)
    pixels = image_np.reshape(-1, 3) #shape: (row*column <n_pixels>, 3)

    kmeans = KMeans(n_clusters=k, random_state=0)
    kmeans.fit(pixels)

    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_.astype(np.uint8)

    compressed_pixels = centroids[labels] #shape (row*column <n_pixels>, 3)
    compressed_img = compressed_pixels.reshape(image_np.shape) #shape(row, column, 3)

    im = Image.fromarray(compressed_img)
    buffer = BytesIO()
    im.save(buffer, format="JPEG")
    compressed_img_disk_size = buffer.tell()
    return compressed_img, compressed_img_disk_size

# __main__
image_path = "flower.jpg"
if os.path.exists(image_path):
    org_image = Image.open(image_path).convert("RGB")
    org_image_size = os.path.getsize(image_path)
    print(f"original image size: {org_image_size} bytes")
else:
    raise "couldn't open image"

k_list = [2,4,8,16,32,64,128]
compressed_imgs = []
compressed_img_sizes = []

for k in k_list:
    compressed_img, compressed_img_size = compression(org_image, k)
    print(
            f"k = {k} -> size after compression: {compressed_img_size} bytes -> "
            f"{(org_image_size-compressed_img_size)/org_image_size*100:.3f}% size reduced"
          )
    compressed_imgs.append(compressed_img)
    compressed_img_sizes.append(compressed_img_size)

fig, axes = plt.subplots(1, len(k_list)+1, figsize=(4*len(k_list), 4))

axes[0].imshow(org_image)
axes[0].set_title("Original")
axes[0].axis('off')

for k in range(len(k_list)):
    axes[k+1].imshow(compressed_imgs[k])
    axes[k+1].set_title (f"k = {k_list[k]}")
    axes[k+1].axis('off')

plt.tight_layout()
plt.show()

save_img = input("Do you want to save compressed images on disk? [Y/n]: ")
if save_img.lower() == 'y':
    for i, k in zip(compressed_imgs, k_list):
        img = Image.fromarray(i)
        img.save(f'compressed k={k}.jpg', format='JPEG')
elif save_img.lower() == 'n':
    pass #IMPORTANT_AND_PRACTICAL
