import cv2
import numpy as np 
import os


WINDOW_NAME = "Draw contour"
IMAGES_FOLDER = r"C:\Projects\Shell-Utils\Azure storage account\downloads\WASTE_QUALITY_PAPER"
IMAGES_COPY_FOLDER = r"C:\Analisi Tecniche\Hera\dataset\trash bin"
OUTPUT_LABEL = r"C:\Analisi Tecniche\Hera\dataset\trash bin labels"
BLACKLIST_FILE = "./blacklist.txt"
WRITE_BLACKLIST = True

def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        nx = float(np.clip(x / w, 0.0, 1.0))
        ny = float(np.clip(y / h, 0.0, 1.0))
        norm_points.extend([f"{nx:.6f}", f"{ny:.6f}"])
        print(f"Clicked at: x={x}, y={y}")
        print(f"normalize: nx={nx}, ny={ny}")
        cv2.circle(param, (x, y), 4, (0, 255, 0), -1)
        cv2.imshow(WINDOW_NAME, param)


if __name__ == "__main__":
    try:
        os.makedirs(OUTPUT_LABEL, exist_ok=True)
        os.makedirs(IMAGES_COPY_FOLDER, exist_ok=True)

        images = []
        points = []
        norm_points = []
        total_images = 0
        index = 0
        blacklist = set()

        if BLACKLIST_FILE:
            black_list_file = open(BLACKLIST_FILE, "a+")
            black_list_file.seek(0)
            blacklist = {line.strip() for line in black_list_file if line.strip()}

        for root, dirs, files in os.walk(IMAGES_FOLDER):
            for file in files:
                if file.endswith("jpeg") and file not in blacklist:
                    images.append(os.path.join(root, file))
                    total_images += 1

        while index < total_images:
            image_path = images[index]
            image_name = os.path.basename(image_path)
            print(f"Processing image: {image_name}")

            #read image
            img = cv2.imread(image_path)
            display_img = img.copy()
            h, w = img.shape[:2]

            #create window
            cv2.namedWindow(WINDOW_NAME)
            cv2.setMouseCallback(WINDOW_NAME, on_mouse, param=display_img)

            #draw points
            while True:
                cv2.imshow(WINDOW_NAME, display_img)
                key = cv2.waitKey(20) & 0xFF  #q to exit
                if key in (ord("q"), 27):
                    break

            #draw contour
            print("drawing contour")
            if len(points) >= 2:
                contour = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(display_img, [contour], isClosed=True, color=(0, 255, 0), thickness=2)
                cv2.imshow(WINDOW_NAME, display_img)

                #wait for either q,r,Esc being pressed to iterate over the next image to be segmented
                while True:
                    key = cv2.waitKey(0) & 0xFF
                    if key in (ord("q"), ord("r"), 27):
                        break

            if key == ord("r"):
                points = []
                norm_points = []
                continue

            #save label
            output = f"{OUTPUT_LABEL}/{image_name.split(".")[0]}.txt"
            with open(output, "w") as f: 
                f.write(f'0 {" ".join(norm_points)}')

            if IMAGES_COPY_FOLDER:
                cv2.imwrite(f"{IMAGES_COPY_FOLDER}/{image_name}", img)

            if BLACKLIST_FILE and WRITE_BLACKLIST:
                black_list_file.write(f"{image_name}\n")
            
            print("Collected points:", norm_points)

            #cleanup
            index += 1
            points = []
            norm_points = []
            cv2.destroyAllWindows()

    finally:
        black_list_file.close()