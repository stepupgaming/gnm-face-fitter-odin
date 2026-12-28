class immutabledict(dict):
    def __hash__(self): return hash(tuple(sorted(map(str, self.items()))))
    def __class_getitem__(cls, k): return cls
