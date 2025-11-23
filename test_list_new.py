import os

image_folder = "./images"  # Set this to your images folder path
output_txt = "test_list.txt"

# Get all frame files and sort numerically
frame_files = sorted(
    [f for f in os.listdir(image_folder) if f.lower().startswith('frame') and f.lower().endswith('.jpg')],
    key=lambda fname: int(fname.replace("Frame", "").replace(".jpg", ""))
)

with open(output_txt, "w") as out_file:
    for fname in frame_files:
        # Extract frame number from filename
        num = int(fname.replace('Frame', '').replace('.jpg', ''))
        label = 1 if 1 <= num <= 21 else 0
        rel_path = os.path.join(image_folder, fname)
        out_file.write(f"{rel_path} {label}\n")

print(f"Test list saved as {output_txt}")
