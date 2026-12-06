import sys
import unittest
from pathlib import Path

import numpy as np


from tools.objects.recover_visible_instance_links import capsule_cells, component_ids, upright_links


class VisibleInstanceLinksTests(unittest.TestCase):
    def test_slender_upright_can_reach_an_observed_panel(self):
        shaft = np.array([(x,y,z) for x in range(2,5) for z in range(2,5) for y in range(23)])
        panel = np.array([(x,31,z) for x in range(10) for z in range(10)])
        observed = np.vstack((shaft,panel))
        labels = component_ids(observed)
        hypotheses = list(upright_links(observed,labels,.007))
        self.assertEqual(len(hypotheses),1)
        added = capsule_cells(*hypotheses[0])
        restored = np.unique(np.vstack((observed,added)),axis=0)
        self.assertEqual(len(np.unique(component_ids(restored))),1)

    def test_no_upright_when_the_observed_panel_is_off_the_axis(self):
        shaft = np.array([(x,y,z) for x in range(2,5) for z in range(2,5) for y in range(23)])
        panel = np.array([(x,31,z) for x in range(8,18) for z in range(10)])
        observed = np.vstack((shaft,panel))
        self.assertEqual(list(upright_links(observed,component_ids(observed),.007)),[])
