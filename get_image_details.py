import pandas as pd

imagesDict = dict()


class ImageDetails:
    def __init__(self, name, count):
        self.name = name
        self.count = count
        self.xmin = []
        self.ymin = []
        self.xmax = []
        self.ymax = []
        self.width = []
        self.height = []

    def setBBoxes(self, xmin, ymin, xmax, ymax, height, width):
        self.xmin.append(xmin)
        self.ymin.append(ymin)
        self.xmax.append(xmax)
        self.ymax.append(ymax)
        self.width.append(width)
        self.height.append(height)

    def getBBoxes(self):
        return self.xmin, self.ymin, self.xmax, self.ymax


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
        imagesDict.setdefault(imgName, ImageDetails(name=imgName, count=0))
    return imagesDict[imgName].getBBoxes()
