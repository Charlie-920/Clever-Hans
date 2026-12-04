# Week 1 Meeting: Topic Selection and Task Allocation

| Item | Details |
| --- | --- |
| Week | Week 1 / First meeting |
| Meeting date | 10 November 2026 |
| Meeting format | In-person meeting in a library study pod |
| Attendees | Chenxi Hu, Shujie Guo, Charlie Wu |
| Main agenda | Select the project topic, allocate responsibilities, and plan the next steps |

## Topic Discussion and Decision

The group initially discussed several possible topics but was concerned that these might overlap with topics chosen by other groups. The members therefore explored further ideas with input from ChatGPT and ultimately selected the current **Clever Hans** topic.

The project investigates whether neural networks rely on simple cues that predict a label instead of learning the features of the object itself. Using Fashion-MNIST, the group will add small white patches whose positions correspond to clothing categories and train a small CNN. The model will then be evaluated when the patch is missing or indicates the wrong category.

During Week 1, the group established a preliminary division of responsibilities and an overall project plan, reserving time for video recording, bug fixes, and final revisions before submission.

The group agreed on the responsibilities and schedule below. All deadlines are **planned dates in 2026** and do not indicate that the tasks have already been completed.

## Responsibilities and Deadlines

### Charlie Wu: Data, Literature, Project Log, and Video Editing

| Task | Planned work | Deadline |
| --- | --- | --- |
| Minimum data version | Implement the patch function and prepare the clean training set, the 100% patch training set, and the clean test set; hand these over to Shujie first | 16 November |
| Complete data version | Prepare the 0%, 100%, and 90% training conditions and the clean, consistent, and misleading test sets; provide example images and a design explanation; freeze the data code after completion | 20 November |
| Literature notes: Geirhos and Shah | Summarise each paper's main points, its relevance to the project, and its predictions for each test set | 22 November |
| Literature notes: Zech | Complete the notes on Zech's paper | 23 November |
| NB3 exercises | Write 2-3 prediction questions, with answers read from cached result files | 1-2 December |
| Individual video segment | Explain the data design and the three test sets; record the segment offline in advance | 1-2 December |
| Independent checks | Run the data module in dl2026 with a fresh kernel and independently run NB1 | Before 2 December |
| Project log | Update on the day of each meeting; record the hypotheses verbatim on 24 November; collect all members' AI usage records by 6 December | Maintain throughout; finalise on 9 December |
| Video editing | Edit the complete video remotely | 7-9 December |

### Shujie Guo: Model and Training

| Task | Planned work | Deadline |
| --- | --- | --- |
| Data module check | Independently run Charlie's data code and check the assertions | 22 November |
| Model and training loop | Implement a small CNN without global average pooling; handle random seeds, result caching, and QUICK mode | 22 November |
| NB1 baseline | Use the clean training set, run at least 3 seeds, tune the learning rate, and analyse variation across runs | 27 November |
| Individual video segment | Explain the model and baseline, then send the segment to Charlie | 6 December |
| Final checks | Run with a fresh kernel in condaenv/dl2026 and check that QUICK mode finishes within 5 minutes | 9 December |

### Chenxi Hu: Experiments and Teaching

| Task | Planned work | Deadline |
| --- | --- | --- |
| NB2 hypotheses | Agree on the hypotheses at the hypothesis meeting and commit them to Git before starting experiments | 24 November |
| Preliminary NB2 results | Send the results to Charlie to support the design of NB3 exercises | 30 November |
| NB2 experiments | Train using data with white patches, evaluate on the three test sets, tune the learning rate separately, and run a sensitivity check for the 90% condition | 4 December |
| Exercise answer check | Check Charlie's questions and answers after the NB2 results are finalised | 5 December |
| Individual video segment | Explain the results and next steps, then send the segment to Charlie | 6 December |
| NB3 teaching notebook | Integrate Charlie's exercises, aiming for students from another group to complete the notebook in about 30 minutes | 9 December |
| Backup video editing | Take over editing if there is still no first draft by 18:00 UK time on 8 December | 8 December |

## Group Schedule

| Activity | Planned date |
| --- | --- |
| Data specification meeting: agree on patch size, patch positions, how to handle the remaining 10% in the 90% version, and the decision not to use data augmentation | 13 November |
| Hypothesis meeting | 24 November |
| Complete trial run | 5 December |
| Final submission: Shujie or Chenxi submits and adds all group members; Charlie checks that his name appears in the submission record | 10 December |

Work sequence: **Charlie's data -> Shujie's model and NB1 -> Chenxi's NB2 -> NB3, video, and project log -> submission**.

## AI Use During This Meeting

The group used **ChatGPT** to help brainstorm possible project topics. After discussing the initial options and concerns about overlap with other groups, the members explored new ideas suggested by ChatGPT and jointly selected the Clever Hans topic.

A specific rejected AI output and the reason for rejecting it have not yet been provided; these details will be added based on the group's actual use.
