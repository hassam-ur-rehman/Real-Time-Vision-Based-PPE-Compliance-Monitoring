# Impact note: privacy, fairness and purpose (draft: edit it, add your own measured results)

**What the system does.** It watches a marked danger zone on a construction site and raises an alert when a worker
stays in it without a helmet or vest for more than 3 seconds. It runs on one local computer; footage does not leave
the site.

## Privacy and data
- **What is stored:** an alert record (time, zone, worker track number, type of violation) and one snapshot per alert
  with the face region blurred. **What is not stored:** raw video, raw frames, names, or anything that identifies a worker.
- **How long:** 7 days (`privacy.retention_days`), then deleted by `python run.py --purge --apply`.
- **Who can see it:** the safety officer, on the site computer. The dashboard listens only on that computer
  (127.0.0.1). Nobody else gets access unless the contractor decides to give it.
- **Limits of the blur:** the blur uses the detected helmet / head box, or the top of the person box when there is none.
  A worker who is lying down, turned away, very small in the picture or only partly seen may have the face outside the
  blurred area. The track number is not a name, but a person who knows the site could still recognise someone from the
  body and clothes.

## Worker consent
Workers must be told that the cameras exist, what the system checks (helmet and vest), what is stored and for how
long, and who can see it. The contractor should do this through the site safety induction and signs at the entrance,
and workers should have a way to ask questions or object. Cameras that were installed earlier for another purpose need
this explanation before the system is switched on.

## Fairness across clothing and skin tone
The system can be less accurate for some groups of workers: darker skin and dark hair in poor light, helmets and vests
of unusual colours (the training data has mostly white and yellow helmets), loose or layered clothing, headscarves or
caps that look like helmets, and workers who are small in the picture. A worker who is missed is unprotected; a worker
who is wrongly flagged is blamed unfairly.
**How we check it:** [fill in after your own runs: compare recall per scene, light level and clothing type on the team's
own labelled frames, using the error cases in `results/error_analysis/error_cases.csv`. Do not claim fairness you have
not measured; say what was and was not tested.]

## Protect, not punish
An alert means "a worker may be in danger now", not "a worker did wrong". We recommend that:
- alerts go to the safety officer to **act immediately** (stop the work, bring the PPE), not to a disciplinary file;
- alert records are **not** used for pay, contracts or dismissal decisions, and are not kept as a history per person;
- there is a way for a worker to say that an alert was wrong, and that is checked by a person;
- the system is reviewed if the false-alarm rate rises (the target is fewer than 2 per hour).
Using it to rank or punish individual workers would damage trust and push workers to avoid the cameras instead of wearing PPE.

## Stakeholders
Safety officer (wants a high recall: no missed violations), workers (privacy, no unfair blame), contractor (cost, legal
duty of care), regulators (labour and data protection rules). The recall target and the false-alarm target trade against
each other; the team's choice and its reason are in the report.
