{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "2270aa5e",
   "metadata": {
    "vscode": {
     "languageId": "plaintext"
    }
   },
   "outputs": [],
   "source": [
    "import numpy as np"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "6c97bb90",
   "metadata": {
    "vscode": {
     "languageId": "plaintext"
    }
   },
   "outputs": [],
   "source": [
    "\n",
    "arr = np.load(\"data/scan_x.npy\")\n",
    "pile = arr[arr[:, -1] == 1, :3]\n",
    "c = pile.mean(0)\n",
    "az = np.degrees(np.arctan2(pile[:, 1] - c[1], pile[:, 0] - c[0]))\n",
    "hist, _ = np.histogram(az, bins=36, range=(-180, 180))\n",
    "print(\"azimuth bins covered:\", (hist > 20).sum(), \"/ 36\")"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
