from data_loading import load_classification_data, load_segmentation_data

Xc, yc = load_classification_data(limit=50)
print("Classification:", Xc.shape, yc.shape, "tumor count:", yc.sum())

Xs, Ys = load_segmentation_data(limit=10)
print("Segmentation:", Xs.shape, Ys.shape)
