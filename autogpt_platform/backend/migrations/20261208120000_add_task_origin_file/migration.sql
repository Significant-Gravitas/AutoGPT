-- A reply that ends with a saved file in a chat with no task becomes a
-- finished task with that file. Additive: existing tasks keep their origin.
ALTER TYPE "ExpertTaskOrigin" ADD VALUE 'FILE';
