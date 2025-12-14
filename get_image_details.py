import pandas as pd
from sklearn.model_selection import train_test_split
import unittest
import os

image_details_dict = dict()
images_dir = "./dataset/image_data"


class ImageDetails:
    def __init__(self, name, path, count):
        self.name = name
        self.count = count
        self.path = path
        self.bboxes = []
        self.size = []

    def set_bBoxes(self, xmin, ymin, xmax, ymax, height, width):
        self.bboxes.append([xmin, ymin, xmax, ymax])
        self.size.append([height, width])

    def get_bBoxes(self):
        return self.bboxes


def get_image_path(image_name):
    return os.path.join(images_dir, image_name)


def extract_head_count(file_path):
    image_details_dict.clear()
    head_count = pd.read_csv(file_path)

    for _, row in head_count.iterrows():
        if len(row["Name"]) == 0:
            continue
        image_details_dict.setdefault(
            row["Name"],
            ImageDetails(row["Name"], get_image_path(row["Name"]), row["HeadCount"]),
        )


def map_bBoxes_to_image(filePath):
    bboxes = pd.read_csv(filePath)

    for _, row in bboxes.iterrows():
        if len(row["Name"]) == 0:
            continue
        if row["Name"] not in image_details_dict:
            image_details_dict.setdefault(
                row["Name"], ImageDetails(row["Name"], get_image_path(row["Name"]), 0)
            )
        image_details_dict[row["Name"]].set_bBoxes(
            xmin=row["xmin"],
            ymin=row["ymin"],
            xmax=row["xmax"],
            ymax=row["ymax"],
            width=row["width"],
            height=row["height"],
        )


def get_image_bBoxes(imgName):
    if imgName not in image_details_dict:
        return None
    return image_details_dict[imgName].get_bBoxes()


def split_into_train_valid_dataset(train_percent=0.8):
    dataframe = pd.DataFrame.from_dict(image_details_dict.keys())

    return train_test_split(dataframe, train_size=train_percent)


def split_train_into_train_valid_dataset(file_name, train_percent=0.8):
    dataframe = pd.DataFrame(pd.read_csv(file_name))

    return train_test_split(dataframe, train_size=train_percent)


class Test_ImageDetails(unittest.TestCase):
    def setUp(self):
        # Make sure the dict is cleared between each test.
        image_details_dict.clear()

    def test_emptyList(self):
        extract_head_count("./testdata/train_empty.csv")
        map_bBoxes_to_image("./testdata/bbox_empty.csv")

        self.assertDictEqual(image_details_dict, dict())

    def test_sampleData(self):
        extract_head_count("./testdata/train_sample_small.csv")
        map_bBoxes_to_image("./testdata/bbox_sample_small.csv")

        self.assertIsNotNone(image_details_dict)
        self.assertEqual(len(image_details_dict), 4)

        imgDetails = image_details_dict["10001.jpg"]
        self.assertEqual("10001.jpg", imgDetails.name)
        self.assertEqual("./dataset/image_data/10001.jpg", imgDetails.path)
        self.assertEqual(4, imgDetails.count)
        self.assertListEqual(
            [
                [192, 199, 230, 235],
                [247, 168, 291, 211],
                [321, 176, 366, 222],
                [355, 183, 387, 214],
            ],
            imgDetails.bboxes,
        )
        self.assertListEqual(
            [
                [408, 612],
                [408, 612],
                [408, 612],
                [408, 612],
            ],
            imgDetails.size,
        )

        imgDetails = image_details_dict["10002.jpg"]
        self.assertEqual("10002.jpg", imgDetails.name)
        self.assertEqual("./dataset/image_data/10002.jpg", imgDetails.path)
        self.assertEqual(4, imgDetails.count)
        self.assertListEqual(
            [
                [339, 165, 378, 202],
                [305, 215, 345, 255],
                [401, 174, 432, 205],
                [424, 176, 456, 208],
            ],
            imgDetails.bboxes,
        )
        self.assertListEqual(
            [
                [408, 612],
                [408, 612],
                [408, 612],
                [408, 612],
            ],
            imgDetails.size,
        )

        imgDetails = image_details_dict["10003.jpg"]
        self.assertEqual("10003.jpg", imgDetails.name)
        self.assertEqual("./dataset/image_data/10003.jpg", imgDetails.path)
        self.assertEqual(2, imgDetails.count)
        self.assertListEqual(
            [
                [54, 6, 253, 196],
                [203, 11, 394, 197],
            ],
            imgDetails.bboxes,
        )
        self.assertListEqual(
            [
                [383, 612],
                [383, 612],
            ],
            imgDetails.size,
        )

        imgDetails = image_details_dict["10004.jpg"]
        self.assertEqual("10004.jpg", imgDetails.name)
        self.assertEqual("./dataset/image_data/10004.jpg", imgDetails.path)
        self.assertEqual(3, imgDetails.count)
        self.assertListEqual(
            [
                [138, 191, 218, 267],
                [404, 186, 544, 319],
                [235, 150, 348, 265],
            ],
            imgDetails.bboxes,
        )
        self.assertListEqual(
            [
                [407, 612],
                [407, 612],
                [407, 612],
            ],
            imgDetails.size,
        )

    def test_get_image_bBoxes_imageNotPresent(self):
        extract_head_count("./testdata/train_sample_small.csv")
        map_bBoxes_to_image("./testdata/bbox_sample_small.csv")

        self.assertIsNotNone(image_details_dict)
        self.assertEqual(len(image_details_dict), 4)

        self.assertIsNone(get_image_bBoxes("keyNotPresent"))

    def test_get_image_bBoxes_bboxesNotPresent(self):
        extract_head_count("./testdata/train_sample_small.csv")

        self.assertIsNotNone(image_details_dict)
        self.assertEqual(len(image_details_dict), 4)

        self.assertListEqual([], get_image_bBoxes("10002.jpg"))

    def test_get_image_bBoxes_imagePresent(self):
        extract_head_count("./testdata/train_sample_small.csv")
        map_bBoxes_to_image("./testdata/bbox_sample_small.csv")

        self.assertIsNotNone(image_details_dict)
        self.assertEqual(len(image_details_dict), 4)

        self.assertListEqual(
            [
                [138, 191, 218, 267],
                [404, 186, 544, 319],
                [235, 150, 348, 265],
            ],
            get_image_bBoxes("10004.jpg"),
        )

    def test_split_train_into_train_valid_dataset(self):
        train_data_keys, valid_data_keys = split_train_into_train_valid_dataset(
            "./testdata/train_sample_large.csv", train_percent=0.9
        )
        self.assertEqual(89, len(train_data_keys))
        self.assertEqual(10, len(valid_data_keys))
        print(valid_data_keys)

        print(valid_data_keys.to_numpy())

        train_data_keys, valid_data_keys = split_train_into_train_valid_dataset(
            "./testdata/train_sample_large.csv", train_percent=0.6
        )
        self.assertEqual(59, len(train_data_keys))
        self.assertEqual(40, len(valid_data_keys))


if __name__ == "__main__":
    unittest.main()
