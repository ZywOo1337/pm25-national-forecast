import unittest
import numpy as np
import pandas as pd
from national_train import fit_transform


class PastPreprocessingTests(unittest.TestCase):
    def test_future_and_unused_station_cannot_change_fit_statistics(self):
        raw=np.arange(24,dtype='float32').reshape(12,2,1)
        train=pd.DataFrame({'target_date_index':[7,8,9],'station_index':[0,0,0]})
        _,before=fit_transform(raw,train)
        changed=raw.copy();changed[9:]=100000.;changed[:,1]=-100000.
        _,after=fit_transform(changed,train)
        for key in before:np.testing.assert_array_equal(before[key],after[key])
        self.assertEqual(before['unique_training_input_days'],9)
        self.assertEqual(float(before['mean'][0]),8.)


if __name__=='__main__':unittest.main()
