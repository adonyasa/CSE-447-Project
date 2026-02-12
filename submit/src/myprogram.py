#!/usr/bin/env python
import os
import string
import random
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter



class MyModel:
    """
    This is a starter model to get you started. Feel free to modify this file.
    """

    def __init__(self, n=3):
        self.n = n
        self.ctx_counts = {}
        self.uni_counts = {}

    @classmethod
    def load_training_data(cls):
        # your code here
        path = os.path.join("data", "train.txt")
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return [f.read()]

    @classmethod
    def load_test_data(cls, fname):
        # your code here
        data = []
        with open(fname) as f:
            for line in f:
                inp = line[:-1]  # the last character is a newline
                data.append(inp)
        return data

    @classmethod
    def write_pred(cls, preds, fname):
        with open(fname, "wt") as f:
            for p in preds:
                f.write("{}\n".format(p))

    def run_train(self, data, work_dir):
        # your code here
        from collections import defaultdict

        n = self.n
        ctx = defaultdict(lambda: defaultdict(int))
        uni = defaultdict(int)

        for text in data:
            if not text:
                continue

            for ch in text:
                uni[ch] += 1

            if len(text) < n + 1:
                continue

            for i in range(n, len(text)):
                key = text[i - n:i]
                nxt = text[i]
                ctx[key][nxt] += 1

        self.uni_counts = dict(uni)
        self.ctx_counts = {k: dict(v) for k, v in ctx.items()}

    def _top3(self, counts_dict):
        items = list(counts_dict.items())
        items.sort(key=lambda x: (-x[1], x[0]))
        out = [ch for ch, _ in items[:3]]
        if not out:
            return "eee"
        while len(out) < 3:
            out.append(out[-1])
        return "".join(out[:3])

    def run_pred(self, data):
        # your code here
        preds = []

        if not self.uni_counts:
            all_chars = string.ascii_letters
            for _ in data:
                preds.append("".join(random.choice(all_chars) for _ in range(3)))
            return preds

        fallback = self._top3(self.uni_counts)

        for inp in data:
            if len(inp) >= self.n:
                key = inp[-self.n:]
                if key in self.ctx_counts:
                    preds.append(self._top3(self.ctx_counts[key]))
                    continue
            preds.append(fallback)

        return preds

    def save(self, work_dir):
        # your code here
        import json

        obj = {
            "n": self.n,
            "uni_counts": self.uni_counts,
            "ctx_counts": self.ctx_counts,
        }
        with open(os.path.join(work_dir, "model.checkpoint"), "w", encoding="utf-8") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, work_dir):
        # your code here
        import json

        with open(os.path.join(work_dir, "model.checkpoint"), "r", encoding="utf-8") as f:
            obj = json.load(f)

        m = MyModel(n=obj.get("n", 3))
        m.uni_counts = obj.get("uni_counts", {})
        m.ctx_counts = obj.get("ctx_counts", {})
        return m


if __name__ == '__main__':
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument('mode', choices=('train', 'test'), help='what to run')
    parser.add_argument('--work_dir', help='where to save', default='work')
    parser.add_argument('--test_data', help='path to test data', default='example/input.txt')
    parser.add_argument('--test_output', help='path to write test predictions', default='pred.txt')
    args = parser.parse_args()

    random.seed(0)

    if args.mode == 'train':
        if not os.path.isdir(args.work_dir):
            print('Making working directory {}'.format(args.work_dir))
            os.makedirs(args.work_dir)
        print('Instatiating model')
        model = MyModel()
        print('Loading training data')
        train_data = MyModel.load_training_data()
        print('Training')
        model.run_train(train_data, args.work_dir)
        print('Saving model')
        model.save(args.work_dir)
    elif args.mode == 'test':
        print('Loading model')
        model = MyModel.load(args.work_dir)
        print('Loading test data from {}'.format(args.test_data))
        test_data = MyModel.load_test_data(args.test_data)
        print('Making predictions')
        pred = model.run_pred(test_data)
        print('Writing predictions to {}'.format(args.test_output))
        assert len(pred) == len(test_data), 'Expected {} predictions but got {}'.format(len(test_data), len(pred))
        model.write_pred(pred, args.test_output)
    else:
        raise NotImplementedError('Unknown mode {}'.format(args.mode))
