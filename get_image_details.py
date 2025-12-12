import pandas as pd
import unittest

imagesDict = dict()


class ImageDetails:
    def __init__(self, name, count):
        self.name = name
        self.count = count
        self.bboxes = []
        self.size = []

    def setBBoxes(self, xmin, ymin, xmax, ymax, height, width):
        self.bboxes.append([xmin, ymin, xmax, ymax])
        self.size.append([height, width])

    def getBBoxes(self):
        return self.bboxes


def extractHeadCount(filePath):
    headCount = pd.read_csv(filePath)

    for _, row in headCount.iterrows():
        imagesDict.setdefault(row["Name"], ImageDetails(row["Name"], row["HeadCount"]))


def mapBBoxesToImage(filePath):
    bboxes = pd.read_csv(filePath)

    for _, row in bboxes.iterrows():
        imagesDict.setdefault(row["Name"], ImageDetails(row["Name"], 0))
        imagesDict[row["Name"]].setBBoxes(
            xmin=row["xmin"],
            ymin=row["ymin"],
            xmax=row["xmax"],
            ymax=row["ymax"],
            width=row["width"],
            height=row["height"],
        )


def getImageBBoxes(imgName):
    if imgName not in imagesDict:
        return None
    return imagesDict[imgName].getBBoxes()


class Test_ImageDetails(unittest.TestCase):
    def setUp(self):
        print("--------- Running setup")
        # Make sure the dict is cleared between each test.
        imagesDict = dict()

    def tearDown(self):
        print("--------- Running teardown")
        # Make sure the dict is cleared between each test.
        imagesDict = dict()

    def test_emptyList(self):
        print("Test: emptyList")
        extractHeadCount("./testdata/train_empty.csv")
        mapBBoxesToImage("./testdata/bbox_empty.csv")

        self.assertDictEqual(imagesDict, dict())

    def test_sampleData(self):
        print("Test: sampleData")
        extractHeadCount("./testdata/train_sample.csv")
        mapBBoxesToImage("./testdata/bbox_sample.csv")

        self.assertIsNotNone(imagesDict)
        self.assertEqual(len(imagesDict), 4)

        imgDetails = imagesDict["10001.jpg"]
        self.assertEqual("10001.jpg", imgDetails.name)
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

        imgDetails = imagesDict["10002.jpg"]
        self.assertEqual("10002.jpg", imgDetails.name)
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

        imgDetails = imagesDict["10003.jpg"]
        self.assertEqual("10003.jpg", imgDetails.name)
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

        imgDetails = imagesDict["10004.jpg"]
        self.assertEqual("10004.jpg", imgDetails.name)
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

    # def test_getImageBBoxes_imageNotPresent(self):
    #     extractHeadCount("./testdata/train_sample.csv")
    #     mapBBoxesToImage("./testdata/bbox_sample.csv")

    #     self.assertIsNotNone(imagesDict)
    #     self.assertEqual(len(imagesDict), 4)

    #     self.assertIsNone(getImageBBoxes("keyNotPresent"))

    def test_getImageBBoxes_imagePresent(self):
        print("Test: imagePresent")
        extractHeadCount("./testdata/train_sample.csv")
        mapBBoxesToImage("./testdata/bbox_sample.csv")

        self.assertIsNotNone(imagesDict)
        self.assertEqual(len(imagesDict), 4)

        self.assertListEqual(
            [
                [407, 612],
                [407, 612],
                [407, 612],
            ],
            getImageBBoxes("10004.jpg"),
        )


if __name__ == "__main__":
    unittest.main()
