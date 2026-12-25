# CV and job matcher

Compares a CV with a folder of job descriptions, sorts the jobs by how well they fit, and lists the words that are missing in the CV.

```
$ python3 main.py
1. test-automation-engineer  (score 0.34)
   in both:         analyze, ci/cd, failures, measurement, pipelines, pytest
   only in the job: automated, automation, connect, devices, jenkins, build

2. robotics-software-engineer  (score 0.28)
   in both:         c++, data, gazebo, ros, software, write
   only in the job: cmake, lidar, mobile, navigation, robotics, robots

3. frontend-developer  (score 0.02)
...
```

It needs Python 3.10 and nothing else. For your own files (plain text, one `.txt` per job):

```
python3 main.py my_cv.txt my_jobs/
```

## How it works

A word counts more if it appears often in one text, and less if it appears in all of them. "Git" is in nearly every software job, so it says little. "Gazebo" says a lot. This is called TF-IDF.

Every text becomes a list of these word weights. Two lists are compared with cosine similarity, which gives 0 when they have no words in common and 1 when they use the same words equally often. The length of the text doesn't matter.

All of it is in `matcher.py`, about 60 lines without libraries. Tests: `pip install pytest`, then `pytest`.

## Limits

It compares words, not meaning. "Automate" and "automated" are two different words for it, and it doesn't know that pytest is a testing tool. Use the score to sort jobs, not as a percentage of how well you fit. Language models with embeddings would handle this better.

The CV and the jobs in `examples/` are made up.
