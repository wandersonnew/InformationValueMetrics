import pandas as pd
import numpy as np


class InformationValue:

    def __init__(self, var1, var2):
        self.variable1 = var1
        self.variable2 = var2

    def tabFreq(self):
        tab_freq = pd.crosstab(
            self.variable1, 
            self.variable2, 
            margins=True, 
            margins_name="Total Geral",
            normalize="columns"
        )

        return tab_freq

    def WOE(self, tab_freq):
        tab_freq["woe"] = tab_freq["Sim"] / tab_freq["Não"]
        return tab_freq

    def logWOE(self, tab_freq):
        tab_freq["logwoe"] = np.log(tab_freq["woe"])
        return tab_freq

    def iv(self, tab_freq):
        tab_freq["IV"] = (tab_freq["Sim"] - tab_freq["Não"]) * tab_freq["logwoe"]
        return tab_freq

    def classifierIV(self, value):
        if value < 0.02:
            return "Very weak"
        elif 0.02 <= value < 0.1:
            return "Weak"
        elif 0.1 <= value < 0.3:
            return "Medium"
        elif 0.3 <= value < 0.5:
            return "Strong"
        else:
            return "Very strong (check for overfitting)"

    def calcIV(self):
        tab_freq = self.tabFreq()
        tab_freq = self.WOE(tab_freq)
        tab_freq = self.logWOE(tab_freq)
        tab_freq = self.iv(tab_freq)

        return (self.classifierIV(tab_freq["IV"].sum()), tab_freq)