use rand::{random, random_bool, random_range};
use rayon::prelude::*;
use std::fmt::Display;

// An evolve-avable piece of the genetic algorithm.
pub trait Evolver: Sync + Send {
    type Input: Sync + Send;
    type Rem: Remainder;

    // Weight is how much of self/other to blend. 0.0 = self, 1.0 = other.
    fn breed(&self, other: &Self, weight: f32) -> Self;
    // Mutation rate is a number 0 through 1.
    // The mutation rate is scaled back with the average error rate.
    fn mutate(&self, rem: &Self::Rem) -> Self;
    // After a certain number of gens, we can add parameters
    fn grow(&self) -> Self;
    // Aka "Error".
    fn remainder(&self, input: &Self::Input) -> Self::Rem;
}

pub trait Remainder: Sync + Send + Display + Clone {
    fn value(&self) -> f32;
}

pub fn evolve<T: Evolver>(
    adam: T,
    max_pool: usize,
    generations: usize,
    grow_interval: usize,
    input: T::Input,
) -> T {
    let mut ga = GeneticAlgorithm::new(adam, max_pool, input);
    for i in 0..generations {
        if i > 1 && i % grow_interval == 0 {
            ga.grow();
        }
        ga.generation();
    }
    ga.best()
}

struct PoolEntry<T: Evolver> {
    entry: T,
    remainder: T::Rem,
}

struct GeneticAlgorithm<T: Evolver> {
    pool: Vec<PoolEntry<T>>,
    max_pool: usize,
    input: T::Input,
    peak_remainder: f32,
}

impl<T: Evolver> GeneticAlgorithm<T> {
    fn new(adam: T, max_pool: usize, input: T::Input) -> Self {
        let mut s = Self {
            pool: vec![],
            max_pool,
            input,
            peak_remainder: 0.0,
        };
        s.pool.push(s.new_entry(adam));
        s.peak_remainder = s.pool[0].remainder.value();
        s
    }

    fn new_entry(&self, val: T) -> PoolEntry<T> {
        let remainder = val.remainder(&self.input);
        PoolEntry {
            entry: val,
            remainder,
        }
    }

    fn grow(&mut self) {
        println!("growing");
        self.pool = self
            .pool
            .iter()
            .map(|p| PoolEntry {
                entry: p.entry.grow(),
                remainder: p.remainder.clone(),
            })
            .collect();
    }

    fn generation(&mut self) {
        let mut last_pool: Vec<PoolEntry<T>> = vec![];
        std::mem::swap(&mut self.pool, &mut last_pool);
        last_pool.sort_by_key(|a| {
            if a.remainder.value().is_nan() {
                1000000
            } else {
                (a.remainder.value() * 99999.0) as i32
            }
        });
        let best_rem = &last_pool[0].remainder;
        let median_rem = &last_pool[last_pool.len() / 2].remainder;
        let random_index = || {
            let r = random_range(0..last_pool.len());
            r >> random_range(2..self.max_pool.ilog2())
        };

        println!(" -- New Generation -- ");
        println!("median remainder  {}", median_rem);
        println!("best remainder    {}", best_rem);
        println!("mutating and calc'ing remainders...");

        self.pool = rayon::iter::repeat_n((), self.max_pool)
            .map(|_| {
                let i = random_index();
                let mutated = if last_pool.len() > 1 && random_bool(0.5) {
                    let j = random_index();
                    let (bred, remainder) = self.breed(&last_pool[i], &last_pool[j]);
                    bred.mutate(&remainder)
                } else {
                    let remainder = &last_pool[i].remainder;
                    last_pool[i].entry.mutate(remainder)
                };
                let entry = self.new_entry(mutated);
                entry
            })
            .collect();
    }

    // returns minimum rem. of both inputs.
    fn breed(&self, a: &PoolEntry<T>, b: &PoolEntry<T>) -> (T, T::Rem) {
        let cross_factor = random::<f32>() / 2.0 + 0.25;
        let bred = a.entry.breed(&b.entry, cross_factor);
        let rem = if a.remainder.value() < b.remainder.value() {
            a.remainder.clone()
        } else {
            b.remainder.clone()
        };
        return (bred, rem);
    }

    fn best(self) -> T {
        self.pool
            .into_iter()
            .reduce(|acc, x| {
                if acc.remainder.value() < x.remainder.value() {
                    acc
                } else {
                    x
                }
            })
            .unwrap()
            .entry
    }
}
