// engine.hpp: include everything needed to run the tracker.
//
//   #include <enkf/engine.hpp>
//
//   enkf::Sequence seq = enkf::load_sequence("data/syn_small");
//   enkf::TrackerConfig tcfg;            // filter settings (sliders)
//   enkf::DetectorConfig dcfg;           // noise settings (sliders)
//   auto tracker = enkf::make_cpu_tracker(tcfg);
//   enkf::CpuDetector det;  enkf::Measurements meas;  enkf::MeasurementTruth truth;
//   enkf::Grader grader;
//   for (uint32_t t = 0; t < seq.num_frames; ++t) {
//       det.run(seq, t, dcfg, meas, truth);
//       tracker->step(meas);                       // tracker sees x, y only
//       grader.score(seq, meas, truth, *tracker);  // grading sees the truth
//       // GUI: draw tracker->tracks() here
//   }

#pragma once

#include <enkf/seq_loader.hpp>
#include <enkf/detector.hpp>
#include <enkf/engine/config.hpp>
#include <enkf/engine/motion.hpp>
#include <enkf/engine/filters.hpp>
#include <enkf/engine/matcher.hpp>
#include <enkf/engine/tracker.hpp>
#include <enkf/engine/grader.hpp>
#include <enkf/engine/fit.hpp>
