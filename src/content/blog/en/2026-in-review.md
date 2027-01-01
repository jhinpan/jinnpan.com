---
title: "2026: Things That Feel Years Ago Were Only Months Ago"
description: "Graduating from Madison, moving to the Bay Area, finding real footing between AI agents and GPU kernels, and the live moments that pulled me back into life."
date: 2027-01-01
tags: ["year-in-review", "personal", "2026", "MLSys"]
category: "Personal"
lang: "en"
---

On the last night of 2026, I sat scrolling through my camera roll. Somewhere mid-scroll I glanced at the corner of the screen and realized it was already 12:06 a.m. in 2027. I was looking at a photo that felt like ancient history; the timestamp at the bottom said April.

It turns out a year can hold memories that feel half a lifetime apart.

Graduating from Madison, moving to the Bay Area, starting full-time, flying back and forth across the Pacific, meeting so many people, and switching the entire background soundtrack of daily life — all of it happened in the same twelve months. Going month by month would only turn into a dry itinerary. Instead, I want to write around the few threads that kept circling in my head all year: actually leaving student life behind, looking for solid ground amid AI's pace of change, and the moments when I finally showed up in person.

## Leaving Madison did not happen on graduation day

At the start of the year, while still in China, I finally visited the Summer Palace in Beijing. Because of *Dragon Raja* (*Longzu*), names like Longevity Hill and the Seventeen-Arch Bridge had lived in my head for years. Standing on that bridge for real did not hit like a cinematic epiphany; it felt quieter, almost slightly surreal — like finally paying off a small promise I made to my younger self.

In Beijing I also finally had dinner in person with open-source friends I had known online for a long time. We had talked through projects, traded links, and debated code in chats and GitHub threads for ages, yet sitting across a table is still completely different: an avatar and a username suddenly turn into a real person who laughs, vents, and orders dishes. After that I traveled to Jingdezhen and back to my hometown with my dad, and stopped in Hangzhou to see friends. I had not left school yet; everything still sat in that soft buffer zone of "about to start, not quite started."

Mid-January brought me back to Madison, and life snapped right back into its familiar rhythm. Wisconsin winter was as unforgiving as ever — half my photos from those weeks are either heavy snow or thick fog. I went skiing, drove to Chicago for an NBA game, and watched the student Spring Festival gala. Most days, though, had no highlights at all: go to my desk, come home for dinner, play a few games, sleep, repeat.

Strangely, scrolling back at the end of the year, the photos that caught me off guard were the dinner tables. Through all my years studying abroad, I was ridiculously lucky with roommates: good company to live with, and people who could put a real spread on the table. Looking at those dishes now, I can practically smell the apartment — and my weight faithfully archived part of those memories too.

I played plenty of games as well. Hit Master in TFT, queued countless games of Dota with friends. At the end of the year I still occasionally fall into the old habit of wondering whether I spent too much time on them, yet whenever I actually remember those nights, what comes back is never the rank or the match history — it is who I queued with, what the room looked like, and whether we were going to raid the kitchen for a late-night snack afterward. Madison's lakes were the same way. Living there, they were just water you passed every day; looking back at the photos after moving away, I realized how much I had actually loved them.

Near the end of spring came my master's graduation ceremony. To my surprise, I barely felt anything intense that day. Put on the gown, take photos, walk the stage, smile with friends — everything ran so smoothly on rails that it never quite registered as a turning point.

The real ending came much later, when I flew back to Madison in late June to pack for my early-July move. I stayed up all night boxing, sorting, and clearing everything out. By the time daylight started coming through the windows, the apartment was completely empty, and even my footsteps echoed a little. Standing in the middle of that bare room where I had lived for two years, it finally landed: graduation was only the ceremony; this was the door actually closing. The routine I had assumed would keep running had stopped.

## Finding solid ground amid AI's pace

Even during those easy last months in Madison, one question never really left me alone.

Early in the year, I wanted to make AI agents take over software engineering and GPU optimization end to end — to build a continuous loop that could inspect a problem, edit code, run evaluations, read profiler traces, and keep iterating on its own. It sounded great on paper. In practice, I spent most of the spring fighting plumbing and edge cases: aligning container environments, stopping evaluation scripts from being gamed, recovering crashed runs, scheduling across GPUs, wiring logs into dashboards. In late January I landed Day-0 ROCm support for Kimi K2.5 in SGLang ([`sglang#17863`](https://github.com/sgl-project/sglang/pull/17863)), and in late February I launched this site, [jinnpan.com](https://jinnpan.com). Through March and April, almost all my energy went into agent workflows and infrastructure.

What unsettled me was not just that the engineering was messy or fell short of expectations. It was how fast the models themselves were moving. You spend two weeks carefully building scaffolding to patch a capability gap, and the next model drops and handles it out of the box. Problems that looked worth months of research in January suddenly stopped mattering by April. Excitement and doubt sat right next to each other: we could build more than ever, yet how much of today's effort would still survive six months from now?

In March I flew to the Bay Area for the first time for GTC. Reading architecture diagrams and spec sheets behind a screen is one thing; standing inside a hall packed with racks, liquid-cooling manifolds, and thousands of people orbiting the same hardware stack is something else entirely. That trip was brief — crashing at a friend's place, running between sessions and dinners, then flying back to Wisconsin. I had no idea I would be moving everything I owned to the same city four months later.

The shift in my work started around late May and into the summer. Back in China, I caught up with friends and spent more time talking face to face with colleagues in Shanghai. My focus gradually settled back onto the ground — away from grand agent architectures floating in midair, and down into [FlyDSL](https://github.com/ROCm/FlyDSL), concrete GPU kernels, and real serving performance. In mid-May I spent two weeks reading `SGLang`, `vLLM`, `gcnasm`, and the compiler stack from the bottom up, writing [From Python to Silicon](/en/blog/from-python-to-silicon/) along the way to fill in my own gaps. At the end of May I opened my first PR to `ROCm/FlyDSL` ([`#564`](https://github.com/ROCm/FlyDSL/pull/564)).

From that point on, the texture of the work changed completely. Unlike the weightless vertigo of the spring, low-level systems give hard feedback: either a backward pass matches the reference or it does not, either autotuning beats hand-picked configs or it does not, either you caught the alignment and synchronization bugs on `gfx1250` or GSM8K collapses. Numbers do not flatter you, and what you land is something someone else can actually build on.

Pulling my public GitHub record at the end of the year surprised even me. Across 2026 I merged 94 pull requests across 13 external public repositories, including 54 in `ROCm/FlyDSL` alone — training backward passes for RMSNorm / LayerNorm / Softmax, an autotuning framework, FP8 FlashAttention, `gfx1250` bring-up fixes, and a CI performance dashboard. In the second half of the year I followed the stack back up into serving, working with colleagues on GLM-5.3 decode monokernels in `sgl-amd-mono` and carrying them into public recipes in [SGLang](https://github.com/sgl-project/sglang/pull/46662) and [InferenceX](https://github.com/SemiAnalysisAI/InferenceX/pull/4875). Late in the year I also worked on sparse MLA training kernels in `Primus-Turbo` and ROCm support in `vime`, landing one last SGLang fix ([`#62785`](https://github.com/sgl-project/sglang/pull/62785)) on December 30. This blog, started in February, quietly grew past forty entries and nine experiments with raw data committed alongside the prose.

Just as importantly, very little of the second half was solo work. Senior teammates helped set direction and untangle messy system boundaries; open-source peers pushed back line by line in code review. Finding people willing to grind through hard problems together during my first year out of school was one of the luckiest parts of 2026.

To be honest, the early-year doubts never disappeared. How many months does a tuned performance number stay ahead? Two model generations from now, how much of today's craft gets automated away? I was still asking myself that in December. Watching the field move sometimes feels faintly absurd — as if everyone is using steadily stronger tools to redo work that was only just finished a few months ago.

What surprised me in November and December was that the two halves of the year — "agents" and "kernels" — eventually met on their own. Having actually hit walls at the bottom of the stack, coming back to kernel-writing agents was no longer about flashy orchestration. It turned into sharper, concrete questions: who owns which decision between the compiler and the kernel author ([Experiment 008](/sources/flydsl-compiler-redesign.html)), why two frontier models take completely different trajectories on the exact same MI355X FP8 GEMM task ([Measure First or Model First](/en/blog/neon-vs-opus-kernel-trajectories/)), and why unit tests stop being enough as a judge once agents rewrite kernels at scale ([Green Test, Red Model](/en/blog/unit-pass-model-fail/), [Formal Verification for GPU Kernels](/en/blog/gpu-kernel-formal-verification/)).

If my thinking about work changed this year, it is probably that I no longer expect any specific trick to age well. Tools and techniques turn over fast. What I hope stays is judgment: how to turn a vague symptom into a testable problem, how to design controlled experiments without fooling yourself, how to publish what *failed* as honestly as what worked (like [the PD disaggregation write-up](/en/blog/glm53-pd-monokernel/), where doubling per-user decode to 474 tok/s still lost to two plain replicas on the same 16 GPUs), and how to move hard things forward with other people. I do not have neat answers yet — I am still figuring it out as I go.

## The Bay Area, a car, and a close call

In July I moved to the Bay Area — apartment hunting, unpacking, settling in, starting full-time. A place of my own, a new desk, new weekend spots. Around the same time I attended a friend's wedding in San Francisco. Everyone around me was stepping into the next chapter, and I was too.

July was hectic, yet looking back I was glowing the whole time. Scrolling through photos from outings with friends that month stopped me cold: I was smiling so wide, carrying that unmistakable energy of landing on a brand-new map. I caught myself muttering that six months of working had worn off some of that spark. That might sound dramatic — maybe it was just a faster rhythm or plain fatigue — but that unguarded ease really had gotten rarer. It felt like an honest reminder: in 2027, I need to make room for more days that feel like that.

This was also the year I finally got my own car. I had waited a long time for it, and seeing it in person and getting into the driver's seat for the first time still felt ridiculously good. Having a car in the Bay Area opens up weekends immediately — driving out to the coast, stopping by a park, or just deciding on a whim to head somewhere nearby without planning days ahead.

Yet an earlier traffic accident left a mark that has not faded. Everyone knows in theory that life is full of uncertainty, until something brushes close enough to make the fear concrete. Afterward I kept tracing the alternate branch in my head: if things had shifted just a tiny bit, what would have happened to the neatly arranged life waiting right behind it — the new city, the new job, the people I had not seen yet? I did not suddenly achieve enlightenment. I just pause half a second longer now before casually saying "maybe next time" or "we'll go later."

## The moments that brought me back were all in person

Looking across the year, almost every time I truly unwound happened live, in the room.

A concert in Shanghai, *The Phantom of the Opera* at the theater, live games, catching the breeze by the ocean with friends. During the World Cup, even though I barely follow football normally, the energy of watching together pulled me right in — shouting and groaning with the room for two hours without thinking once about code or benchmarks.

In the fall I went to several esports tournaments in a row. Watching players, teams, and arenas I had stared at on a monitor for years turn into real lights dimming and a real crowd erupting still gave me goosebumps. Seeing players and teams I have followed for so long still up on stage fighting for a championship hit harder than I expected. When I first watched them play, I was still in school; now my life has crossed several stages and cities, and I can still jump out of my seat over the exact same kind of win.

Showing up in person is never spotless. Travel is tiring, logistics fall apart, and events you hyped up can disappoint. Yet by December, those are the exact memories that stuck: remembering a match brings back the whole trip around it; remembering a meetup brings back who was sitting at the table and what made everyone lose it laughing. Meanwhile, plenty of work emergencies that felt urgent at the time have faded so completely I cannot even recall what the fire was about.

I realized I run on two completely different yardsticks. At work, I reflexively ask how long a lead will last and whether the return justifies another two weeks. Flipping through a year of photos, I never judge life that way. A roommate's home-cooked dinner, a catch-up across time zones, an afternoon doing nothing by the coast — none of those need long-term compounding, and no next-generation model is going to make them obsolete. Being happy in the moment, and still smiling when you remember it in December, is already more than enough.

That is probably why I want to show up to more things in person next year: keep paying attention to where technology is going, while leaving enough room to actually live the life I wanted to live in the first place.

## Full circle into 2027

Near the end of the year I went back to Shanghai and Beijing and saw some of the same people I had met back in January. Sitting down to talk about work and how the year went felt like completing a loop. The places were the same; almost everything else had shifted.

Looking only at GitHub, projects, and work logs, it is easy enough to summarize 2026 as a clean list of output. Closing my laptop and flipping through the camera roll, though, I wanted to keep the other half too: tables full of food my roommates cooked, a friend's wedding, an echoing empty apartment, Madison's lakes, and group photos where nobody remembers the joke anymore, only how hard everyone was laughing.

Honestly, I did not end the year feeling especially serene. I still get frustrated by attempts that go nowhere, still worry I am not doing well enough, and still get tired trying to keep up with how fast everything shifts. There is no point editing those feelings out just to sound wiser; they belong right beside the good parts, because all of it happened in 2026.

In 2027, I want to keep digging into agents, GPU kernels, and the technical problems I genuinely care about. Outside of work, I want to take tennis seriously, get out more, go to more live events, and see friends more often — and finally pull out the things I bought over the past year and left sitting untouched.

As for what this year actually meant, it will probably take another year or two of distance to see clearly. For now, I am just writing it down — so that next time I flip back to these photos, I can still remember what it felt like to be right in the middle of it.
